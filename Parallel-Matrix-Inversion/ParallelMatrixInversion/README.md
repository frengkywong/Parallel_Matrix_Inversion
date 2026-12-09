# Parallel Matrix Inversion
Build the original Visual Studio solution in Release x64 with MS-MPI and CUDA Toolkit installed as appropriate. Dataset files are separate. Each TXT starts with N, followed by N rows of N whitespace-separated numbers. Run an executable and enter the full dataset path, or pass it as the first argument. Examples from the executable directory (adjust paths):

```powershell
.\SequentialInversion.exe C:\datasets\matrix_128.txt
.\OpenMPInversion.exe C:\datasets\matrix_128.txt 3 4
mpiexec -n 4 .\MPIInversion.exe C:\datasets\matrix_128.txt
.\CudaTestRun.exe C:\datasets\matrix_128.txt
```
OpenMP optional arguments are repeats and threads; otherwise it prompts for threads. File loading is outside existing timers. Existing algorithm timing boundaries are retained and differ slightly between implementations. Validation is outside the inversion timers. Upload source and datasets to separate folders/repositories as required; do not include build output. To submit code only, use this project folder without datasets.
