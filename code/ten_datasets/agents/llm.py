"""A minimal, transparent agent loop on the Claude Messages API with tool use.

Every agent in every condition (single, fixed team, meta-designed team, and the
meta-agent itself) is a ClaudeAgent. Only the prompt, tools and wiring differ.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., str]          # fn(ctx, agent_name, **inputs) -> str

    def api_def(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


def make_client(llm_cfg: dict):
    """Reads ANTHROPIC_API_KEY. If your key is not scoped to a workspace, also set
    ANTHROPIC_WORKSPACE_ID=wrkspc_... (sent as the anthropic-workspace-id header)."""
    from anthropic import Anthropic
    kwargs = {"max_retries": llm_cfg.get("max_retries", 5)}
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    if ws:
        kwargs["default_headers"] = {"anthropic-workspace-id": ws}
    return Anthropic(**kwargs)


def _dump(block) -> Any:
    return block.model_dump() if hasattr(block, "model_dump") else block


class ClaudeAgent:
    def __init__(self, name: str, system_prompt: str, tools: list[Tool], ctx, llm_cfg: dict,
                 client=None, max_turns: int = 30):
        self.name, self.system, self.tools = name, system_prompt, {t.name: t for t in tools}
        self.ctx, self.cfg, self.max_turns = ctx, llm_cfg, max_turns
        self.client = client or ctx.client
        self.transcript = os.path.join(ctx.workspace, "transcripts", f"{name}.jsonl")
        os.makedirs(os.path.dirname(self.transcript), exist_ok=True)

    def _log(self, kind: str, payload):
        with open(self.transcript, "a") as f:
            f.write(json.dumps({"t": time.time(), "agent": self.name, "kind": kind, "data": payload},
                               default=str) + "\n")

    @staticmethod
    def _with_cache_breakpoint(messages):
        """Copy of messages with a cache breakpoint on the LAST user message, so the growing conversation is
        read from the prompt cache on the next call instead of being re-sent at full price. Only the copy is
        marked, so at most 2 breakpoints are used (system prompt + latest message)."""
        if not messages or messages[-1]["role"] != "user":
            return messages
        last = dict(messages[-1])
        content = last["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        content = [dict(b) if isinstance(b, dict) else b for b in content]
        if content and isinstance(content[-1], dict):
            content[-1]["cache_control"] = {"type": "ephemeral"}
        last["content"] = content
        return messages[:-1] + [last]

    def _call(self, messages):
        if self.cfg.get("cache_conversation", False):
            messages = self._with_cache_breakpoint(messages)
        kwargs = dict(
            model=self.cfg["model"],
            max_tokens=self.cfg["max_tokens"],
            # cache the (long, unchanging) system prompt across calls
            system=[{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
            tools=[t.api_def() for t in self.tools.values()],
            messages=messages,
        )
        if self.cfg.get("thinking", "adaptive") == "adaptive":
            kwargs["thinking"] = {"type": "adaptive"}
        # streaming avoids HTTP timeouts on long responses. If the API credit runs out, WAIT (do not crash):
        # check again every 10 minutes for up to `credit_wait_hours`, so a top-up lets the search continue.
        waited, limit = 0.0, float(self.cfg.get("credit_wait_hours", 48)) * 3600
        while True:
            try:
                with self.client.messages.stream(**kwargs) as stream:
                    return stream.get_final_message()
            except Exception as e:
                msg = str(e).lower()
                if not ("credit balance" in msg or "billing" in msg) or waited >= limit:
                    raise
                if waited == 0:
                    self._log("wait", "API credit too low; waiting for a top-up (checking every 10 min)")
                    print(f"[{time.strftime('%H:%M')}] {self.name}: API credit too low; waiting for a top-up", flush=True)
                time.sleep(600)
                waited += 600

    def run(self, user_message: str) -> str:
        """One session: loop until the model stops calling tools or max_turns is hit.
        Returns the model's final text (its report)."""
        messages = [{"role": "user", "content": user_message}]
        self._log("user", user_message)
        final_text = ""
        for turn in range(self.max_turns):
            if self.ctx.ledger.tokens_exhausted():
                self._log("stop", "token budget exhausted")
                return final_text + "\n[stopped: LLM token budget exhausted]"
            resp = self._call(messages)
            u = resp.usage
            self.ctx.ledger.charge_tokens(self.name, {
                "input": getattr(u, "input_tokens", 0),
                "output": getattr(u, "output_tokens", 0),
                "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
                "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
            })
            self._log("assistant", [_dump(b) for b in resp.content])
            # keep full content (incl. thinking blocks) so the model keeps its reasoning context
            messages.append({"role": "assistant", "content": resp.content})
            texts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
            if texts:
                final_text = "\n".join(texts)
            if resp.stop_reason != "tool_use":
                if resp.stop_reason == "max_tokens":
                    final_text += "\n[truncated: max_tokens]"
                return final_text
            results = []
            for b in resp.content:
                if getattr(b, "type", "") != "tool_use":
                    continue
                tool = self.tools.get(b.name)
                try:
                    if tool is None:
                        raise ValueError(f"unknown tool {b.name}")
                    out, err = tool.fn(self.ctx, self.name, **(b.input or {})), False
                except TypeError as e:
                    out, err = f"bad arguments for {b.name}: {e}", True
                except Exception as e:  # tool errors go back to the model, not crash the trial
                    out, err = f"{type(e).__name__}: {e}", True
                if isinstance(out, list):   # content blocks (text + images), e.g. view_samples
                    self._log("tool", {"name": b.name, "input": b.input, "error": err, "output": [
                        x.get("text") if x.get("type") == "text" else "[image]" for x in out]})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": err})
                    continue
                out = out if isinstance(out, str) else json.dumps(out, default=str)
                self._log("tool", {"name": b.name, "input": b.input, "output": out[:20000], "error": err})
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out[:50000],
                                "is_error": err})
            messages.append({"role": "user", "content": results})
        return final_text + "\n[stopped: max turns for this session]"
