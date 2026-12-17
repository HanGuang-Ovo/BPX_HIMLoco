"""兼容原导出命令，参数和输出位置保持不变。"""
if __package__:
    from .export_policy import export, main
else:
    from export_policy import export, main

if __name__ == "__main__":
    main()
