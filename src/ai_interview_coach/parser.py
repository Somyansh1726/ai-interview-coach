import re
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PyPdfError

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_RESUME_CHARS = 8000

COMMON_TECH_SKILLS = {
    "python", "javascript", "typescript", "react", "nextjs", "node",
    "fastapi", "django", "flask", "sql", "postgresql", "mongodb", "redis",
    "docker", "kubernetes", "aws", "gcp", "azure", "git", "github",
    "linux", "rest api", "restful", "graphql", "pytest", "ci/cd",
    "machine learning", "deep learning", "nlp", "llm", "rag", "langchain",
    "crewai", "mcp", "ollama", "pydantic", "figma", "ui/ux", "html", "css",
    "tailwind", "java", "c++", "golang", "erp", "system design",
}


def normalize_text(text: str, max_chars: int = MAX_RESUME_CHARS) -> str:
    """Collapse noisy PDF whitespace and enforce a safe context-length cap."""
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = cleaned.strip()

    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "\n...[truncated]"
    return cleaned


def extract_resume_text(file_path: Path, max_chars: int = MAX_RESUME_CHARS) -> str:
    """Extract and normalize text from a local .pdf, .txt, or .md resume."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Resume file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported resume format '{suffix}'. "
            f"Use one of: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if suffix == ".pdf":
        try:
            reader = PdfReader(str(file_path))
            pages = [(page.extract_text() or "") for page in reader.pages]
            raw_text = "\n\n".join(pages)
        except FileNotDecryptedError as exc:
            raise ValueError(
                "This PDF is password-protected. Export an unlocked PDF or upload a .txt file."
            ) from exc
        except PyPdfError as exc:
            raise ValueError(f"Could not read PDF file: {exc}") from exc
    else:
        raw_bytes = file_path.read_bytes()
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raw_text = raw_bytes.decode("cp1252", errors="replace")

    normalized = normalize_text(raw_text, max_chars=max_chars)
    if not normalized:
        raise ValueError("Could not extract any readable text from the resume.")
    return normalized


def find_skills_in_text(text: str) -> set[str]:
    """Detect known technical skills mentioned in a resume or job description."""
    lowered = text.lower()
    found: set[str] = set()
    for skill in COMMON_TECH_SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
        if re.search(pattern, lowered):
            found.add(skill)
    return found


def compute_skill_gap(resume_text: str, job_description: str) -> tuple[list[str], list[str]]:
    """Return (matched_skills, missing_skills) comparing resume against JD."""
    resume_skills = find_skills_in_text(resume_text)
    jd_skills = find_skills_in_text(job_description)

    matched = sorted(resume_skills & jd_skills)
    missing = sorted(jd_skills - resume_skills)
    return matched, missing