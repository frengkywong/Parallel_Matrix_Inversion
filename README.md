## CUDA Configuration and Execution

Different NVIDIA GPUs have different Compute Capabilities. Therefore, the CUDA Code Generation setting may need to be configured according to the GPU installed on the computer to ensure compatibility and successful execution.

### Step 1: Open Project Properties

1. Open `ParallelMatrixInversion.sln` using Microsoft Visual Studio.
2. In Solution Explorer, right-click the `CudaTestRun` project.
3. Select **Properties**.

### Step 2: Configure the Project

Set the following options:

- **Configuration:** All Configurations
- **Platform:** x64

### Step 3: Configure CUDA Code Generation

Navigate to:

`Configuration Properties → CUDA C/C++ → Device → Code Generation`

Select the appropriate Code Generation value based on your NVIDIA GPU.

| GPU | Architecture | Compute Capability | Code Generation |
|---|---|---|---|
| GTX 1650 | Turing | 7.5 | `compute_75,sm_75` |
| RTX 2060 | Turing | 7.5 | `compute_75,sm_75` |
| RTX 3050 | Ampere | 8.6 | `compute_86,sm_86` |
| RTX 3060 | Ampere | 8.6 | `compute_86,sm_86` |
| RTX 4050 | Ada Lovelace | 8.9 | `compute_89,sm_89` |
| RTX 4060 | Ada Lovelace | 8.9 | `compute_89,sm_89` |
| RTX 5060 | Blackwell | 12.0 | `compute_120,sm_120` |

For example, if your computer uses an NVIDIA GeForce RTX 4060, set the Code Generation value to:

```text
compute_89,sm_89
```

Alternatively, to support multiple GPU architectures, enter the following values:

```text
compute_75,sm_75;compute_86,sm_86;compute_89,sm_89;compute_120,sm_120
```

Ensure that the installed CUDA Toolkit supports all the specified architectures. Compute Capability 12.0 requires CUDA Toolkit 12.8 or a compatible newer version.

Click **Apply**, followed by **OK**, to save the configuration.

### Step 4: Clean and Rebuild the Solution

After modifying the Code Generation settings, perform the following steps:

1. Navigate to **Build → Clean Solution**.
2. Navigate to **Build → Rebuild Solution**.
3. Ensure that the compilation completes successfully without errors.

### Step 5: Execute the CUDA Program

Open PowerShell or Terminal and navigate to the executable directory:

```powershell
cd "C:\ParallelMatrixInversion_Code\ParallelMatrixInversion\x64\Debug"
```

Execute the CUDA program with the dataset file path as an argument:

```powershell
.\CudaTestRun.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"
```

Replace the dataset file path with the actual location of the dataset on your computer. Other matrix sizes can be tested by specifying the corresponding dataset file.

### Step 6: Verify GPU and CUDA Compatibility (Optional)

To check the installed NVIDIA GPU:

```powershell
nvidia-smi
```

To check the GPU Compute Capability:

```powershell
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

To check the installed CUDA Toolkit version:

```powershell
nvcc --version
```

To check the GPU architectures supported by the installed CUDA compiler:

```powershell
nvcc --list-gpu-code
```

### Important Notes

- Ensure that a compatible NVIDIA GPU, NVIDIA driver, CUDA Toolkit and Microsoft Visual Studio C++ development environment are installed.
- The Code Generation settings are stored in the `CudaTestRun.vcxproj` file.
- The `.vs`, `x64` and `x86` directories are excluded from the GitHub repository because they contain automatically generated files.
- Users must rebuild the project after downloading it from GitHub to generate the executable files.
- The executable and dataset paths provided above are examples and should be adjusted according to the actual directory structure on the user's computer.
- If the CUDA program fails to execute due to GPU architecture incompatibility, update the Code Generation settings and rebuild the solution.

Before using the command line,do the step :
1.Right click the project and click the terminal or  go to view and click the terminal
2.Go to Build and click the Build Solution
3.cd ..\x64\Release or cd "C:\Parallel-Matrix-Inversion\ParallelMatrixInversion\x64\Release"

Command line in the terminal
1. Sequential
.\SequentialInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"


2. OpenMP
.\OpenMPInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt" 3 4


- 3：Repeat Test（Repeats）
- 4：Threads of numbers
  
3. MPI
mpiexec -n 4 .\MPIInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"


- -n 4：using 4  Processes。
4. CUDA
.\CudaTestRun.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"

Command for  Run 10 time
1. Sequential — Run 10 Times
for ($i=1; $i -le 10; $i++) {
    Write-Host "`nTrial $i"
    .\SequentialInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"
}


2. OpenMP — Run 10 Times
OpenMP Code already support Repeats Trials so not  need to Loop。
.\OpenMPInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt" 10 4
10 - Repeat Trial of 10 time
4  - 4 process


- 10 = Repeats Trial
- 4 = OpenMP Threads
  program will automate calculate OpenMP Total Average Execution Time。
3. MPI — Run 10 Times
for ($i=1; $i -le 10; $i++) {
    Write-Host "`nTrial $i"
    mpiexec -n 4 .\MPIInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"
}

If want to change the matrix size?
"C:\Matrix_Datasets\dataset\matrix_128.txt" change to -> "C:\Matrix_Datasets\dataset\matrix_256.txt" or else

Based on your path ,if your path is storing in the C Drive ,you can follow the path. If else, please check you path , copy your path that install the Matrix_Datasets


4. CUDA — Run 10 Times
for ($i=1; $i -le 10; $i++) {
    Write-Host "`nTrial $i"
    .\CudaTestRun.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"
}
