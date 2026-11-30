Task: crack segmentation on Crack500 (same data, split and training protocol as the PoolingCrack paper).

What matters (from the supervisors):
- accuracy (mDS)
- speed (inference time)
- model size (parameters)

If accuracy is saturated, work on making the model faster and smaller.
Design efficient architectures yourselves, not built-in architectures or methods from libraries: in each run, design something, test it, and improve it.
The goal is a model that can be used in practice, e.g. on drones or other small devices.
Use the GPU budget well and return the best final model at the end.
