#!/bin/sh
# stop every python process of this runtime running server.py (the python child, not only the outer shell)
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -like '*exl3-gfx1201-inkling*server.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force; 'stopped ' + \$_.ProcessId }"
