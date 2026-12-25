@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "BIN_DIR=%~dp0"
set "EXT_ROOT=%BIN_DIR%.."
if "%EXT_ROOT:~-1%"=="\" set "EXT_ROOT=%EXT_ROOT:~0,-1%"
set "LITYX_EXT_ROOT=%EXT_ROOT%"
set "LX_HOME=%USERPROFILE%\.lityx"
set "LX_REV=20.2.19-lai1"
set "CUR_REV="
if exist "%LX_HOME%\.toolchain_rev" set /p CUR_REV=<"%LX_HOME%\.toolchain_rev"
if defined CUR_REV set "CUR_REV=%CUR_REV: =%"

set "FAST_REV="
if exist "%LX_HOME%\.fast_rev" set /p FAST_REV=<"%LX_HOME%\.fast_rev"
if defined FAST_REV set "FAST_REV=%FAST_REV: =%"

if "%~1"=="" goto :usage
if /I "%~1"=="run" goto :cmd_run
if /I "%~1"=="runai" goto :cmd_run
if /I "%~1"=="chat" goto :cmd_run
if /I "%~1"=="run-native" goto :cmd_run_native
if /I "%~1"=="check" goto :cmd_run
if /I "%~1"=="version" goto :cmd_run
if /I "%~1"=="--version" goto :cmd_run
if /I "%~1"=="-v" goto :cmd_run
if /I "%~1"=="build" goto :cmd_build
if /I "%~1"=="setup" goto :cmd_setup
goto :usage

:cmd_run
rem Fast path: only use lx-fast.exe when its revision matches LX_REV so LAI1 is always present.
if "%FAST_REV%"=="%LX_REV%" if exist "%LX_HOME%\bin\lx-fast.exe" goto :run_fast_native
if "%CUR_REV%"=="%LX_REV%" if exist "%LX_HOME%\bin\lx-fast.exe" goto :run_fast_native

rem Auto-rebuild lx-fast.exe (C++ only, no Rust required) when outdated or missing.
call :build_fast_quiet
if not errorlevel 1 if exist "%LX_HOME%\bin\lx-fast.exe" goto :run_fast_native
if /I "%~1"=="runai" goto :err_no_lai_engine
if /I "%~1"=="chat" goto :err_no_lai_engine
if /I "%~2"=="test" goto :err_no_lai_engine
if exist "%BIN_DIR%lx-fast.exe" goto :run_bin_fast_native

rem Slow fallback (only when no C++ compiler is installed): check if 3D needs lx-native.exe
if not "%~2"=="" (
  findstr /I /C:"ligame.begin_3d" /C:"ligame.end_3d" /C:"ligame.set_camera3d" /C:"ligame.look_at3d" /C:"ligame.cube3d" /C:"ligame.box3d" /C:"ligame.plane3d" /C:"ligame.floor_checker3d" /C:"ligame.sphere3d" /C:"ligame.cylinder3d" /C:"ligame.cone3d" /C:"ligame.pyramid3d" /C:"ligame.torus3d" /C:"ligame.terrain3d" /C:"ligame.grid3d" /C:"ligame.mesh_new" /C:"ligame.mesh_draw" /C:"ligame.tex_procedural" /C:"ligame.tex_load_bmp" /C:"ligame.draw_sky" /C:"ffi.load" "%~2" >nul 2>nul
  if not errorlevel 1 goto :cmd_run_native_file
)

where node >nul 2>nul
if not errorlevel 1 goto :run_with_node
if defined LITYX_NODE_BIN goto :run_with_electron
echo [Lityx] Neither native lx-fast.exe nor Node runtime was found. Run 'lx setup' to build the native runner.
exit /b 1

:err_no_lai_engine
echo [Lityx] LAI1 engine could not be built. Ensure g++ or clang++ is installed and check "%LX_HOME%\setup.log".
if exist "%LX_HOME%\setup.log" type "%LX_HOME%\setup.log"
exit /b 1

:run_fast_native
"%LX_HOME%\bin\lx-fast.exe" %*
exit /b %ERRORLEVEL%

:run_bin_fast_native
"%BIN_DIR%lx-fast.exe" %*
exit /b %ERRORLEVEL%

:run_with_node
node "%BIN_DIR%lx-vm.js" %*
exit /b %ERRORLEVEL%

:run_with_electron
set "ELECTRON_RUN_AS_NODE=1"
"%LITYX_NODE_BIN%" "%BIN_DIR%lx-vm.js" %*
exit /b %ERRORLEVEL%

:cmd_build
if "%CUR_REV%"=="%LX_REV%" if exist "%LX_HOME%\bin\lx-native.exe" goto :invoke_native
if exist "%BIN_DIR%lx-native.exe" goto :invoke_bin_native
if not "%CUR_REV%"=="%LX_REV%" goto :rebuild_for_update
if exist "%LX_HOME%\bin\lx-native.exe" goto :invoke_native
:rebuild_for_update
call :build_toolchain_quiet
if errorlevel 1 exit /b 1
goto :invoke_native

:cmd_run_native
if "%~2"=="" goto :usage
:cmd_run_native_file
if "%CUR_REV%"=="%LX_REV%" if exist "%LX_HOME%\bin\lx-native.exe" goto :run_native_home
if exist "%BIN_DIR%lx-native.exe" goto :run_native_bundled
if exist "%LX_HOME%\bin\lx-native.exe" goto :run_native_home
echo [Lityx] Native compiler not found. Rebuild the bundled compiler with scripts\rebuild-embedded-compiler.ps1.
exit /b 1
:run_native_bundled
"%BIN_DIR%lx-native.exe" run "%~2"
exit /b %ERRORLEVEL%
:run_native_home
"%LX_HOME%\bin\lx-native.exe" run "%~2"
exit /b %ERRORLEVEL%

:cmd_setup
call :build_toolchain_verbose
exit /b %ERRORLEVEL%

:invoke_native
"%LX_HOME%\bin\lx-native.exe" %*
exit /b %ERRORLEVEL%

:invoke_bin_native
"%BIN_DIR%lx-native.exe" %*
exit /b %ERRORLEVEL%

:build_toolchain_verbose
set "VERBOSE_SETUP=1"
goto :do_toolchain_build

:build_toolchain_quiet
set "VERBOSE_SETUP=0"
goto :do_toolchain_build

:build_fast_quiet
set "CXX_COMPILER="
where clang++ >nul 2>nul
if not errorlevel 1 set "CXX_COMPILER=clang++"
if "%CXX_COMPILER%"=="" where g++ >nul 2>nul && set "CXX_COMPILER=g++"
if "%CXX_COMPILER%"=="" exit /b 1
if not exist "%LX_HOME%\bin" mkdir "%LX_HOME%\bin" >nul 2>&1
set "SETUP_LOG=%LX_HOME%\setup.log"
"%CXX_COMPILER%" -std=c++17 -O3 -funroll-loops -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -I "%EXT_ROOT%\compiler\cpp-runtime\include" "%EXT_ROOT%\compiler\cpp-vm\lityx_fast_vm.cpp" -o "%LX_HOME%\bin\lx-fast.exe" -lgdi32 -luser32 -lws2_32 -lshell32 -ladvapi32 > "%SETUP_LOG%" 2>&1
if errorlevel 1 exit /b 1
echo %LX_REV%> "%LX_HOME%\.fast_rev"
set "FAST_REV=%LX_REV%"
exit /b 0

:do_toolchain_build
set "CXX_COMPILER="
where clang++ >nul 2>nul
if not errorlevel 1 set "CXX_COMPILER=clang++"
if "%CXX_COMPILER%"=="" where g++ >nul 2>nul && set "CXX_COMPILER=g++"
if "%CXX_COMPILER%"=="" goto :err_no_cxx

if not exist "%LX_HOME%\bin" mkdir "%LX_HOME%\bin" >nul 2>&1
if not exist "%LX_HOME%\lib" mkdir "%LX_HOME%\lib" >nul 2>&1
if not exist "%LX_HOME%\target" mkdir "%LX_HOME%\target" >nul 2>&1

set "SETUP_LOG=%LX_HOME%\setup.log"
if "%VERBOSE_SETUP%"=="1" echo [Lityx] Compiling native C++ Fast-VM and LAI1 engine...
"%CXX_COMPILER%" -std=c++17 -O3 -funroll-loops -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -I "%EXT_ROOT%\compiler\cpp-runtime\include" "%EXT_ROOT%\compiler\cpp-vm\lityx_fast_vm.cpp" -o "%LX_HOME%\bin\lx-fast.exe" -lgdi32 -luser32 -lws2_32 -lshell32 -ladvapi32 > "%SETUP_LOG%" 2>&1
if errorlevel 1 goto :setup_failed
echo %LX_REV%> "%LX_HOME%\.fast_rev"
set "FAST_REV=%LX_REV%"

where cargo >nul 2>nul
if errorlevel 1 goto :err_no_cargo

if "%VERBOSE_SETUP%"=="1" echo [Lityx] Compiling C++ Mark-and-Sweep GC, OpenGL 3.3 GPU runtime & C ABI...
"%CXX_COMPILER%" -std=c++17 -O3 -funroll-loops -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -DLITYX_BUILD_SHARED -DLITYX_SEPARATE_GL_BACKEND -c -I "%EXT_ROOT%\compiler\cpp-runtime\include" "%EXT_ROOT%\compiler\cpp-runtime\src\lityx_gc.cpp" -o "%LX_HOME%\lib\lityx_gc.obj" >> "%SETUP_LOG%" 2>&1
if errorlevel 1 goto :setup_failed
"%CXX_COMPILER%" -std=c++17 -O3 -funroll-loops -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -DLITYX_BUILD_SHARED -DLITYX_SEPARATE_GL_BACKEND -c -I "%EXT_ROOT%\compiler\cpp-runtime\include" "%EXT_ROOT%\compiler\cpp-runtime\src\lityx_runtime.cpp" -o "%LX_HOME%\lib\lityx_runtime.obj" >> "%SETUP_LOG%" 2>&1
if errorlevel 1 goto :setup_failed
"%CXX_COMPILER%" -std=c++17 -O3 -funroll-loops -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -DLITYX_BUILD_SHARED -DLITYX_SEPARATE_GL_BACKEND -c -I "%EXT_ROOT%\compiler\cpp-runtime\include" "%EXT_ROOT%\compiler\cpp-runtime\src\lityx_stdlib.cpp" -o "%LX_HOME%\lib\lityx_stdlib.obj" >> "%SETUP_LOG%" 2>&1
if errorlevel 1 goto :setup_failed
"%CXX_COMPILER%" -std=c++17 -O3 -funroll-loops -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -DLITYX_BUILD_SHARED -DLITYX_SEPARATE_GL_BACKEND -c -I "%EXT_ROOT%\compiler\cpp-runtime\include" "%EXT_ROOT%\compiler\cpp-runtime\src\lityx_gl_backend.cpp" -o "%LX_HOME%\lib\lityx_gl_backend.obj" >> "%SETUP_LOG%" 2>&1
if errorlevel 1 goto :setup_failed
"%CXX_COMPILER%" -std=c++17 -O3 -funroll-loops -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -DLITYX_BUILD_SHARED -DLITYX_SEPARATE_GL_BACKEND -c -I "%EXT_ROOT%\compiler\cpp-runtime\include" "%EXT_ROOT%\compiler\cpp-runtime\src\lityx_c_api.cpp" -o "%LX_HOME%\lib\lityx_c_api.obj" >> "%SETUP_LOG%" 2>&1
if errorlevel 1 goto :setup_failed
"%CXX_COMPILER%" -std=c++17 -O3 -funroll-loops -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -DLITYX_BUILD_SHARED -DLITYX_SEPARATE_GL_BACKEND -c -I "%EXT_ROOT%\compiler\cpp-runtime\include" "%EXT_ROOT%\compiler\cpp-runtime\src\lityx_lai.cpp" -o "%LX_HOME%\lib\lityx_lai.obj" >> "%SETUP_LOG%" 2>&1
if errorlevel 1 goto :setup_failed
echo %LX_REV%> "%LX_HOME%\lib\.runtime_rev"

if "%VERBOSE_SETUP%"=="1" echo [Lityx] Building Rust LLVM compiler frontend...
cargo build --release --quiet --manifest-path "%EXT_ROOT%\compiler\rust-frontend\Cargo.toml" --target-dir "%LX_HOME%\target" >> "%SETUP_LOG%" 2>&1
if errorlevel 1 goto :setup_failed

copy /y "%LX_HOME%\target\release\lx.exe" "%LX_HOME%\bin\lx-native.exe" >nul 2>&1
if errorlevel 1 goto :setup_failed
echo %LX_REV%> "%LX_HOME%\.toolchain_rev"
set "CUR_REV=%LX_REV%"
if "%VERBOSE_SETUP%"=="1" echo [Lityx] Toolchain ready.
exit /b 0

:err_no_cargo
echo [Lityx] Rust cargo/rustc is required for 'lx build' native LLVM compilation.
echo [Lityx] Use 'lx run file.lx' to execute directly, or install Rust from https://rustup.rs
exit /b 1

:err_no_cxx
echo [Lityx] C++/LLVM clang++ is required for 'lx build' native LLVM compilation.
echo [Lityx] Use 'lx run file.lx' to execute directly, or install LLVM from https://releases.llvm.org
exit /b 1

:setup_failed
echo [Lityx] Native toolchain build failed. Details:
type "%SETUP_LOG%"
exit /b 1

:usage
echo Lityx CLI v20.0.0 (UTF-8 TR + LAI1 Transformer + LiGame 3D OpenGL 3.3 + C ABI)
echo   lx run ^<file.lx^>                       Run Lityx file immediately
echo   lx run test ^<model.lai^>                Open lightweight HTML/CSS LAI1 test app
echo   lx runai^|chat ^<model.lai^> [--ask q]     Single-load terminal chat with a .lai model
echo   lx build ^<file.lx^> [-o out]            Compile via Rust + C++ + LLVM to native binary
echo   lx build ^<file.lx^> --shared [-o lib]   Compile C-ABI shared library (.dll) + .h header
echo   lx build ^<file.lx^> --emit-llvm         Emit SSA LLVM IR
echo   lx check ^<file.lx^>                     Check syntax and package rules
echo   lx setup                                 Build native Fast-VM and Rust + C++ LLVM toolchain
exit /b 1
