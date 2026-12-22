# Getting started

[Manual](index.md) · [API](api.md) · [Examples](examples.md)

Choose one language. Run the commands from the repository root.
The common example minimizes $\sum_{j=1}^2(x_j-\pi)^2$ over $[-10,10]^2$.
Look for two coordinates close to 3.14159, a cost near zero and 10,100 evaluations.

## Python

Use Python 3.10 or later. NumPy is the only runtime dependency.
From macOS or Linux, start with a clean environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/python/quickstart.py
```

In Windows PowerShell, use `py -m venv .venv` and
`.\.venv\Scripts\Activate.ps1`, then run the same last two commands.
For development use `python -m pip install -e .`. In another project, install
the local wheel instead or pass the absolute source directory to pip.
Use `python -c "import cpso; print(cpso.__version__, cpso.__file__)"` to
confirm the active installation. The distribution is named `myCPSO` and
the import is `cpso`. Avoid naming a script `cpso.py`.

## MATLAB

Open the repository as the current folder. Add only the parent of the
`+cpso` package. The solver uses base MATLAB.

```matlab
addpath(fullfile(pwd,'matlab'))
which cpso.minimize -all
help cpso.minimize
run('examples/matlab/quickstart.m')
```

To use the sources in a different project, add the same absolute folder to
that session's path. Once you have a tested toolbox, install the `.mltbx`
using MATLAB and remove the source directory from the path to avoid shadowing.
MATLAB R2025b is the initial CI target. See [verification](verification.md) for status.

## C++17

A compiler and the standard library suffice. On macOS or Linux run

```bash
c++ -std=c++17 -O2 -Icpp/include examples/cpp/quickstart.cpp -o /tmp/cpso-demo
/tmp/cpso-demo
```

For CMake, use 3.20 or newer for these commands. On Windows choose a writable
absolute install prefix and replace `$PWD` as appropriate for your shell.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix "$PWD/build/prefix"
```

An independent project can now configure with
`-DCMAKE_PREFIX_PATH=/absolute/path/to/build/prefix` and use

```cmake
find_package(cpso CONFIG REQUIRED)
target_link_libraries(my_program PRIVATE cpso::cpso)
```

The [external consumer](../cpp/tests/consumer/CMakeLists.txt) exercises this path.
For a vendored source tree use `add_subdirectory(path/to/cpso)` in place of
`find_package`. The installed package exposes `cpso_VERSION_STRING`.
For this release, use `find_package(cpso 2.0.0 EXACT CONFIG REQUIRED)` to pin the version.
