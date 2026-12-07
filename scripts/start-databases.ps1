$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$distro = 'PaperRAG-Docker'

# Keep the WSL distribution running while this Windows session is active.
Start-Process -WindowStyle Hidden -FilePath 'wsl.exe' -ArgumentList @(
    '--distribution', $distro, '--user', 'root', '--cd', '/', '--exec',
    '/usr/bin/flock', '--nonblock', '/run/paperrag-keepalive.lock',
    '/usr/bin/sleep', 'infinity'
)
& wsl.exe --distribution $distro --user root --cd / --exec systemctl start docker
if ($LASTEXITCODE -ne 0) {
    throw "Docker Engine could not start in $distro."
}
& wsl.exe --distribution $distro --user root --cd $projectRoot --exec docker compose --profile milvus --profile neo4j up --detach --wait --wait-timeout 240
if ($LASTEXITCODE -ne 0) {
    throw 'Milvus or Neo4j failed to become healthy. Inspect the Compose logs in PaperRAG-Docker.'
}
