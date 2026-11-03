param(
    [ValidateSet('Build','Simulate','Open')][string]$Stage = 'Build',
    [string]$VivadoRoot = 'F:\Xilinx\Vivado\2024.2',
    [string]$VitisRoot = 'F:\Xilinx\Vitis\2024.2'
)
$ErrorActionPreference = 'Stop'
$work = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot 'build_workspace'))
if ($work.StartsWith('C:\',[StringComparison]::OrdinalIgnoreCase)) {
    throw 'Keep this project and all build output on the workspace drive, not C:'
}
New-Item -ItemType Directory -Path $work -Force | Out-Null
$mapping = (& subst.exe R: 2>$null | Out-String).Trim()
if (Test-Path 'R:\') {
    $mappings = (& subst.exe | Out-String)
    if (-not $mappings.Contains($work)) { throw 'R: is occupied by another location' }
} else {
    & subst.exe R: $work
    if ($LASTEXITCODE -ne 0) { throw 'Unable to map workspace as R:' }
}
# R: is an alias to the F: workspace, not another storage location. Preserve it
# while Vivado is open, because generated project references use this ASCII path.
foreach ($file in @('build_robot.tcl','implement_global.tcl','build_all_hls.tcl','fix_video_timing.tcl',
                   'simulate_io.tcl','robot_io.v','robot_inputs.xdc','tb_robot_io.v')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination (Join-Path $work $file) -Force
}
New-Item -ItemType Directory -Path (Join-Path $work 'tmp') -Force | Out-Null
$saved = @{}
foreach ($key in @('TEMP','TMP','XILINX_LOCAL_USER_DATA','PROCESSOR_ARCHITECTURE')) {
    $saved[$key] = [Environment]::GetEnvironmentVariable($key,'Process')
}
try {
    $env:TEMP = 'R:\tmp'
    $env:TMP = 'R:\tmp'
    $env:XILINX_LOCAL_USER_DATA = 'no'
    if (-not $env:PROCESSOR_ARCHITECTURE) { $env:PROCESSOR_ARCHITECTURE = 'AMD64' }
    $vivado = Join-Path $VivadoRoot 'bin\vivado.bat'
    Push-Location 'R:\'
    try {
        if ($Stage -eq 'Open') {
            & $vivado 'R:/robot_build/robot_base.xpr'
        } elseif ($Stage -eq 'Simulate') {
            & $vivado -mode batch -source R:/simulate_io.tcl -log R:/rtl_test.log -journal R:/rtl_test.jou
            if ($LASTEXITCODE -ne 0) { throw 'RTL simulation failed; inspect R:/rtl_test.log' }
        } else {
            if (-not (Test-Path -LiteralPath 'R:\PYNQ-3.1\boards\Pynq-Z2\base\base.tcl')) {
                throw 'Extract official PYNQ v3.1 into build_workspace/PYNQ-3.1 first; see BUILD_README.txt'
            }
            & (Join-Path $VitisRoot 'bin\vitis-run.bat') --mode hls --tcl R:/build_all_hls.tcl
            if ($LASTEXITCODE -ne 0) { throw 'HLS export failed' }
            $output = 'R:/robot_build_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
            & $vivado -mode batch -source R:/build_robot.tcl -log R:/rebuild.log -journal R:/rebuild.jou -tclargs R:/PYNQ-3.1 $output
            if ($LASTEXITCODE -ne 0) { throw 'Build failed; inspect R:/rebuild.log' }
            Write-Output "Matching firmware files: $output/robot_base.bit and robot_base.hwh"
        }
    } finally { Pop-Location }
} finally {
    foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key,$saved[$key],'Process') }
}
