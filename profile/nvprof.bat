@echo off
rem Hardware counters with nvprof (Pascal; Nsight Compute 2024 does not support sm_6x).
rem Needs an elevated prompt on Windows unless "GPU performance counters for all users" is enabled.
rem usage: profile\nvprof.bat OUT.csv [workload args...]
cd /d "%~dp0.."
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\extras\CUPTI\lib64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;%PATH%"
set OUT=%1
shift
set ARGS=
:loop
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto loop
:run
nvprof --profile-from-start off --print-gpu-trace --csv --log-file "%OUT%" ^
  --metrics achieved_occupancy,sm_efficiency,issue_slot_utilization,ipc,flop_count_sp,flop_sp_efficiency,inst_executed,inst_fp_32,inst_integer,inst_executed_shared_loads,inst_executed_shared_stores,inst_executed_global_loads,shared_load_transactions,shared_store_transactions,shared_efficiency,shared_utilization,local_load_transactions,local_store_transactions,dram_read_bytes,dram_write_bytes,dram_read_throughput,dram_write_throughput,dram_utilization,l2_utilization,tex_cache_hit_rate,stall_exec_dependency,stall_memory_dependency,stall_pipe_busy,stall_sync,stall_memory_throttle,stall_not_selected,stall_inst_fetch,stall_texture,stall_other,stall_constant_memory_dependency ^
  python profile\workload.py %ARGS%
echo exit=%ERRORLEVEL%
