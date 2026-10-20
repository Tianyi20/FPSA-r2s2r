import warp as wp

@wp.kernel
def my_kernel(a: wp.array(dtype=float)):
    i = wp.tid()
    wp.printf("tid = %d\n", i)

a = wp.array([10.0, 20.0, 30.0], dtype=float)

wp.launch(
    kernel=my_kernel,
    dim=3,
    inputs=[a]
)