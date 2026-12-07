import ftfy
import re
def clean_text(text: str) -> str:
    """修复异常 Unicode/连字，并将换行与特殊空白折叠为单个普通空格。"""
    if not text:
        return ""
    fixed=ftfy.fix_text(text=text)
    return re.sub(pattern=r"\s+", repl=" ", string=fixed).strip()
