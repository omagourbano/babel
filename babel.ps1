# Atalho local (gitignored) — configura ambiente e chama o Babel no venv do E:.
# Uso:  .\babel.ps1 info
#       .\babel.ps1 record -o E:\babel-env\voices\minha_voz.wav
#       .\babel.ps1 run -v E:\babel-env\voices\minha_voz.wav -t en
$env:HF_HOME = "E:\babel-env\hf"
$env:TMP = "E:\babel-env\tmp"
$env:TEMP = "E:\babel-env\tmp"
$env:COQUI_TOS_AGREED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
& "E:\babel-env\.venv\Scripts\python.exe" -m babel.cli @args
