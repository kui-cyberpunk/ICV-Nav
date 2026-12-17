# 模块运行入口。执行 python -m icv_nav 时进入命令行程序。
from .cli import main

raise SystemExit(main())
