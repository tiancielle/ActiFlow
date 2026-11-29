# ActiFlow : création de l'environnement dédié (Windows / PowerShell)
# Usage : clic droit > "Exécuter avec PowerShell", ou dans un terminal : .\setup_env.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$EnvName = "actiflow"

# 1. Trouver une version de Python compatible (3.11 de préférence)
#    a) via le lanceur "py" s'il est installé ; b) sinon dans les dossiers d'installation standard
$pyCmd = $null; $py = $null
foreach ($v in @("3.11", "3.12", "3.10")) {
    try { & py "-$v" -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $pyCmd = @("py", "-$v"); $py = $v; break } } catch {}
}
if (-not $pyCmd) {
    foreach ($v in @("311", "312", "310")) {
        foreach ($root in @("$env:LOCALAPPDATA\Programs\Python", "C:\Program Files", "C:\")) {
            $exe = Join-Path $root "Python$v\python.exe"
            if (Test-Path $exe) { $pyCmd = @($exe); $py = $v.Insert(1, "."); break }
        }
        if ($pyCmd) { break }
    }
}
if (-not $pyCmd) {
    Write-Host "Python 3.10, 3.11 ou 3.12 introuvable. Installe Python 3.11 depuis https://www.python.org (cocher 'Add to PATH')." -ForegroundColor Red
    exit 1
}
Write-Host "Python $py trouvé ($($pyCmd -join ' '))" -ForegroundColor Green

# 2. Créer l'environnement virtuel (dossier .venv, affiché sous le nom 'actiflow')
if (-not (Test-Path ".venv")) {
    $pyArgs = @($pyCmd | Select-Object -Skip 1) + @("-m", "venv", ".venv", "--prompt", $EnvName)
    & $pyCmd[0] @pyArgs
    Write-Host "Environnement '$EnvName' créé" -ForegroundColor Green
}

# 3. Installer les dépendances
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Package du projet (src/actiflow) en mode éditable : les notebooks font "from actiflow import ..."
& .\.venv\Scripts\python.exe -m pip install -e .

# 4. Enregistrer le kernel Jupyter 'actiflow' (sélectionné automatiquement par le notebook)
& .\.venv\Scripts\python.exe -m ipykernel install --user --name $EnvName --display-name "Python ($EnvName)"

# 5. Vérification
& .\.venv\Scripts\python.exe -c "import cv2, sklearn, actiflow; print('OpenCV', cv2.__version__, '| scikit-learn', sklearn.__version__, '| actiflow', actiflow.__version__)"
Write-Host ""
Write-Host "Terminé. Pour lancer le projet :" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\activate"
Write-Host "  jupyter lab"
