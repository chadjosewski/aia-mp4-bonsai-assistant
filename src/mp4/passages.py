"""How retrieved passages are put before a model, whether it answers from them or orders them."""

from .schemas import Chunk


def build_prompt(query: str, chunks: list[Chunk]) -> str:
    """The passages, numbered from 1 and fenced in tags, then the question."""
    # The text may come from anyone's PDF. With no "<" left in it, it cannot close its own tag
    # or open another.
    passages = "\n\n".join(
        f'<passage number="{n}">\n{c.content.replace("<", "\u2039")}\n</passage>'
        for n, c in enumerate(chunks, 1)
    )
    return f"{passages}\n\nQuestion: {query}"
