"""チャンクを埋め込むときに本文の前につける文脈

宿題の資料のように、どの回も同じ構成の資料は、本文だけを埋め込むと回の違いがベクトルに表れない。
そのため「第4回の宿題」と聞いても、ほかの回の宿題が上位に来る。回の名前と資料名を前につけて
埋め込み、回を名指しした質問で区別できるようにする。保存する本文（AI に返す文や引用）は変えない。
"""


def chunk_embedding_text(*, lecture_title: str, material_title: str, chunk_text: str) -> str:
    """埋め込みに渡す文。回の名前と資料名の表記（第2回／第二回）が違っても、両方が入る"""
    return f"{lecture_title} {material_title}\n{chunk_text}"
