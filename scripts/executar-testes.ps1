param([string[]]$Testes = @(), [string]$Relatorio = 'pesquisas/testes_v5.xml')
$ErrorActionPreference = 'Stop'
$raizProjeto = Split-Path $PSScriptRoot -Parent
$pythonProjeto = Join-Path $raizProjeto '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonProjeto)) {
    throw 'Crie .venv sem --system-site-packages e instale requirements.lock.txt e requirements-nli.lock.txt.'
}
$temporarioProjeto = Join-Path $raizProjeto 'tmp'
New-Item -ItemType Directory -Force -Path $temporarioProjeto | Out-Null
$variaveis = @('TEMP','TMP','PYTHONNOUSERSITE')
$anteriores = @{}
foreach ($nomeVariavel in $variaveis) { $anteriores[$nomeVariavel] = [Environment]::GetEnvironmentVariable($nomeVariavel, 'Process') }
Push-Location $raizProjeto
try {
    $env:TEMP = $temporarioProjeto
    $env:TMP = $temporarioProjeto
    $env:PYTHONNOUSERSITE = '1'
    & $pythonProjeto -c "import site; assert not site.ENABLE_USER_SITE, 'Dependência oculta do perfil do usuário'"
    if ($LASTEXITCODE -ne 0) { throw 'Ambiente não isolado.' }
    $pastaTestes = Join-Path $temporarioProjeto ('pytest-' + [guid]::NewGuid().ToString('N'))
    & $pythonProjeto -m pytest @Testes -q --capture=sys --timeout=60 "--basetemp=$pastaTestes" "--junitxml=$Relatorio"
    $codigoTestes = $LASTEXITCODE
} finally {
    foreach ($nomeVariavel in $variaveis) { [Environment]::SetEnvironmentVariable($nomeVariavel, $anteriores[$nomeVariavel], 'Process') }
    Pop-Location
}
exit $codigoTestes
