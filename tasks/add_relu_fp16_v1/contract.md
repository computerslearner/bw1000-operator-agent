# AddReLU-FP16 development contract

a+b is rounded to float16 before ReLU. Both inputs and the single output are float16. No broadcasting.

Forward only. Contiguous inputs on one device. Bounded finite development inputs in [-1, 1]. Original inputs and previous outputs must remain intact. Development tolerances below are provisional.
