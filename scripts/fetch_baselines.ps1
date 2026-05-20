param(
  [string]$OutDir = "external/baselines"
)

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

if (-not (Test-Path "$OutDir/MASS")) {
  git clone https://github.com/AnsonAiTRAY/MASS "$OutDir/MASS"
}

if (-not (Test-Path "$OutDir/AttnSleep")) {
  git clone https://github.com/emadeldeen24/AttnSleep "$OutDir/AttnSleep"
}
