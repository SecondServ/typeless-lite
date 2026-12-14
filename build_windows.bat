@echo off
rem Build LiteTypeless.exe (Windows). Program goes to dist\LiteTypeless\
rem Your data next to the exe (.env, config.json, learned.json, history, recordings) is kept.
rem Close LiteTypeless before running this.
cd /d "%~dp0"
python -m pip install -r requirements.txt pyinstaller || goto :err
python -m PyInstaller --noconfirm --clean --windowed --name LiteTypeless --icon icon.ico --distpath dist_new ^
  --collect-data sv_ttk --collect-all uiautomation --collect-submodules pycaw --hidden-import comtypes.stream ^
  --exclude-module jedi --exclude-module matplotlib --exclude-module pandas --exclude-module IPython ^
  --exclude-module scipy --exclude-module pytest ^
  --add-data "prompt.txt;." --add-data "prompt_smooth.txt;." --add-data "prompt_translate.txt;." --add-data "prompt_edit.txt;." ^
  --add-data "dictionary.txt;." --add-data "README.md;." dictate.py || goto :err
if not exist dist\LiteTypeless mkdir dist\LiteTypeless
if exist dist\LiteTypeless\_internal rmdir /s /q dist\LiteTypeless\_internal
xcopy /e /i /q dist_new\LiteTypeless\_internal dist\LiteTypeless\_internal >nul || goto :err
copy /y dist_new\LiteTypeless\LiteTypeless.exe dist\LiteTypeless\ >nul || goto :err
copy /y README.md dist\LiteTypeless\ >nul
rmdir /s /q dist_new
echo.
echo Done: dist\LiteTypeless\LiteTypeless.exe
pause
exit /b 0
:err
echo Build failed. Is LiteTypeless still running? Close it and try again.
pause
exit /b 1
