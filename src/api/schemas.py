from pydantic import BaseModel, ConfigDict, Field


class Input(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class Search(Input):
    document_id: int | None = Field(None, ge=1)
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(3, ge=1, le=20)


class Chat(Input):
    document_id: int | None = Field(None, ge=1)
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(3, ge=1, le=20)
    conversation_id: int | None = Field(None, ge=1)


class Title(Input):
    title: str = Field("New conversation", min_length=1, max_length=120)


class Conversation(BaseModel):
    id: int
    title: str
    created_at: str
    updated_at: str


class Document(BaseModel):
    id: int
    name: str
    digest: str
    created_at: str
    updated_at: str


class Page(BaseModel):
    source: str
    page: int | None
    text: str


class Detail(Document):
    pages: list[Page]


class Chunk(Page):
    chunk_id: int
    document_id: int


class Hit(Chunk):
    similarity_score: float


class Citation(BaseModel):
    citation: int
    source: str
    page: int | None
    similarity_score: float
    chunk_id: int | None


class Reply(BaseModel):
    conversation_id: int
    answer: str
    sources: list[Citation]


class Message(BaseModel):
    id: int
    role: str
    content: str
    created_at: str
    sources: list[Citation]


class Upload(BaseModel):
    id: int
    duplicate: bool
    chunks: int


class Index(BaseModel):
    model: str
    checksum: str
    vectors: int
    updated_at: str


class Statistics(BaseModel):
    documents: int
    chunks: int
    messages: int
    conversations: int


class Health(BaseModel):
    status: str
