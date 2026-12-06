# Windows 打包方案

`slskin` 本地客户端采用 **PyInstaller (One-Dir 模式)** 进行 Windows 分发打包，确保目标机器无需预装 Python 环境。

## 打包步骤

1. 在 Python 3.12 虚拟环境中安装打包依赖：
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -e ".[packaging]"
   ```
2. 执行打包：
   ```powershell
   .\.venv\Scripts\pyinstaller.exe packaging\slskin_client.spec
   ```
3. 产物位于 `dist\slskin-studio\slskin-studio.exe`，可直接压缩分发或接入 Inno Setup / MSIX 制作安装程序。
4. `slskin_cloud`（FastAPI/Uvicorn）在打包配置中通过 `excludes` 排除，避免将服务端依赖打入桌面客户端。
