# Windows DMM 汉化识别

在包含本改动的桌面版里，从「插件 → 从文件夹安装」选择此目录并同意启用。打开侧栏「日文／汉化识别」，填写本机 DMM Localify 的 `local-files/genericTrans` 路径，按回车，再点「汉化」。切换后重新启动待运行的任务，让 Python 进程重读词表。点「日文」可切回原识别。

词表由本地文件生成。可选的完整偶像卡及支援卡别名也可用本地资料导出。在安装插件之前，用初星助手环境运行下面的命令并替换两个目录：

```powershell
python export_card_names.py --master "路径/hiro-console/master" --master-trans "路径/local-files/masterTrans"
```

生成的 `card-names.json` 放在插件清单旁。分享问题时可以提供页面类型与短文字片段，请留在本机的文件包括主数据库、汉化词表全量导出和对局资料。

启用汉化后，在高置信度 OCR、布局与重复图块一致时，助手会在本机 `plugin-data/localify-recognition/visual-v1/` 保存最多 8 张固定控件切片。设置 `HIRO_LOCALIFY_LEARN=0` 可停止新采集。见[识别范围、缓存管理和待测清单](../../docs/localify-recognition.md)。
