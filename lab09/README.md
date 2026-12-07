LAB 9: BENCHMARKING AND ACCELERATION CONCEPTS



Project Overview



This lab evaluates the performance and efficiency of a Fashion-MNIST Convolutional Neural Network using PyTorch and ONNX Runtime.



Experiments Completed



1\. Benchmark protocol

2\. Single-sample latency measurement

3\. Throughput against batch size

4\. CPU thread scaling

5\. Roofline-style experiment

6\. Energy and carbon estimation using CodeCarbon

7\. PyTorch versus ONNX Runtime comparison



Hardware Environment



Processor: Intel Core i7-1355U

CPU cores: 10

Logical threads: 12

Device: CPU

Python: 3.12



Software and Libraries



\- PyTorch 2.3.1

\- ONNX Runtime 1.18.0

\- NumPy 1.26.4

\- Matplotlib 3.9.0

\- CodeCarbon 3.3.3



Results



\- Single-sample mean latency: 2.4764 ms

\- Highest batch throughput: 370.99 samples/second at batch size 64

\- Highest thread throughput: 1558.73 samples/second at 8 threads

\- Matrix multiplication performance: 63.81 GFLOP/s maximum

\- Element-wise addition bandwidth: 11.05 GB/s

\- ONNX Runtime speedup: 2.838 times



Folder Structure



lab09/

&#x20;   src/

&#x20;       latency\_benchmark.py

&#x20;       throughput\_benchmark.py

&#x20;       thread\_benchmark.py

&#x20;       roofline\_benchmark.py

&#x20;       energy\_benchmark.py

&#x20;       runtime\_comparison.py



&#x20;   results/

&#x20;       benchmark\_protocol.md

&#x20;       lab09\_final\_report.md

&#x20;       latency\_results.json

&#x20;       latency\_histogram.png

&#x20;       throughput\_results.json

&#x20;       throughput\_vs\_batch\_size.png

&#x20;       thread\_scaling\_results.json

&#x20;       thread\_scaling.png

&#x20;       roofline\_results.json

&#x20;       matmul\_performance.png

&#x20;       energy\_carbon\_results.json

&#x20;       training\_emissions.csv

&#x20;       inference\_emissions.csv

&#x20;       runtime\_comparison\_results.json



How to Run



Activate the project environment:



.venv\_lab08\\Scripts\\activate



Run the benchmark scripts from the repository root:



python lab09\\src\\latency\_benchmark.py



python lab09\\src\\throughput\_benchmark.py



python lab09\\src\\thread\_benchmark.py



python lab09\\src\\roofline\_benchmark.py



python lab09\\src\\energy\_benchmark.py



python lab09\\src\\runtime\_comparison.py



Conclusion



The experiments demonstrate the importance of controlled benchmarking, hardware-aware optimisation, inference acceleration and energy-efficiency measurement in machine learning systems.

