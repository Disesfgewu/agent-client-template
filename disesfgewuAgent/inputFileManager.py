import asyncio
import io
import os
import struct
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Callable, Optional, Tuple
from pypdf import PdfReader
from pptx import Presentation
from openpyxl import load_workbook
from docx import Document

from disesfgewuAgent.model import Attachment, guess_media_type, media_kind


class inputFileManager:

    SUPPORTED_FORMATS = {
        ".txt", ".md", ".pdf", ".xlsx", ".docx", ".pptx",
        ".jpg", ".jpeg", ".png", ".zip", ".tar", ".gz", ".tgz",
    }
    ARCHIVE_EXTRACT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".py", ".js", ".ts", ".html", ".css", ".xml", ".pdf", ".xlsx", ".docx", ".pptx"}
    MAX_ARCHIVE_MEMBERS = 50
    MAX_ARCHIVE_MEMBER_BYTES = 10 * 1024 * 1024
    MAX_ARCHIVE_TOTAL_BYTES = 50 * 1024 * 1024

    # Images a vision model receives natively (see toAttachment). The first
    # four are accepted as-is by every provider; the rest are converted.
    NATIVE_IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
    AV_EXTENSIONS = {".mp3", ".wav", ".m4a", ".mp4", ".mov", ".webm"}
    # Providers reject images above ~5 MB and downscale anything with a long
    # edge over ~1.5-2k px anyway, so larger inputs only cost upload time.
    MAX_IMAGE_BYTES = 3_500_000
    MAX_IMAGE_EDGE = 2000

    @staticmethod
    def isImage(filepath: str) -> bool:
        return Path(filepath).suffix.lower() in inputFileManager.IMAGE_EXTENSIONS

    @staticmethod
    def _prepareImage(filepath: str) -> Attachment:
        path = Path(filepath)
        media_type = guess_media_type(filepath)
        size = path.stat().st_size
        dims = inputFileManager._readImageDimensions(filepath)
        fits = size <= inputFileManager.MAX_IMAGE_BYTES and (
            dims is None or max(dims) <= inputFileManager.MAX_IMAGE_EDGE
        )
        if media_type in inputFileManager.NATIVE_IMAGE_TYPES and fits:
            return Attachment.from_bytes(path.read_bytes(), media_type, path.name)
        # Too big, or a format (BMP/TIFF) providers do not take: re-encode.
        try:
            from PIL import Image
        except ImportError:
            raise ValueError(
                f"{path.name} must be resized or converted before it can be sent; "
                "install Pillow (pip install Pillow)"
            )
        with Image.open(filepath) as img:
            img.seek(0)  # first frame of an animated / multi-page image
            has_alpha = img.mode in ("RGBA", "LA", "P") and (
                img.mode != "P" or "transparency" in img.info
            )
            img = img.convert("RGBA" if has_alpha else "RGB")
            img.thumbnail((inputFileManager.MAX_IMAGE_EDGE, inputFileManager.MAX_IMAGE_EDGE))
            buf = io.BytesIO()
            if has_alpha:
                img.save(buf, "PNG", optimize=True)
                out_type = "image/png"
            else:
                img.save(buf, "JPEG", quality=88, optimize=True)
                out_type = "image/jpeg"
            # Still too heavy (a huge PNG with alpha): shrink until it fits.
            while buf.tell() > inputFileManager.MAX_IMAGE_BYTES and max(img.size) > 256:
                img = img.resize((max(1, img.width * 3 // 4), max(1, img.height * 3 // 4)))
                buf = io.BytesIO()
                img.save(buf, "PNG" if has_alpha else "JPEG", **({} if has_alpha else {"quality": 80}))
        return Attachment.from_bytes(buf.getvalue(), out_type, path.name)

    @staticmethod
    def toAttachment(filepath: str) -> Optional[Attachment]:
        """The file as native model input, or None when it is a text-like file.

        Images are passed through when small enough and otherwise downscaled /
        converted to JPEG or PNG. PDFs, audio and video are attached as-is.
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        ext = path.suffix.lower()
        if ext in inputFileManager.IMAGE_EXTENSIONS:
            return inputFileManager._prepareImage(filepath)
        if ext == ".pdf" or ext in inputFileManager.AV_EXTENSIONS:
            return Attachment.from_path(filepath)
        return None

    @staticmethod
    def collectAttachments(filepaths: list, supports: Callable[[str], bool], nativePdf: str = "auto") -> tuple:
        """Pick the files to send natively. Returns (attachments, notes).

        ``supports(kind)`` says whether any model accepts that kind. Images,
        audio and video are attached whenever a model can take them. A PDF is
        attached when ``nativePdf`` is "always", or - with "auto" - when it has
        no extractable text (a scan), where the text route would give nothing.
        ``notes`` maps a file path to a line describing what happened.
        """
        attachments, notes = [], {}
        for filepath in filepaths:
            ext = Path(filepath).suffix.lower()
            if ext in inputFileManager.IMAGE_EXTENSIONS:
                kind = "image"
            elif ext == ".pdf":
                kind = "pdf"
            elif ext in inputFileManager.AV_EXTENSIONS:
                kind = media_kind(guess_media_type(filepath))
            else:
                continue
            if kind == "pdf":
                if nativePdf == "never":
                    continue
                if nativePdf == "auto":
                    try:
                        if inputFileManager._extractPdf(filepath).strip():
                            continue
                    except Exception:
                        pass
            if not supports(kind):
                notes[filepath] = f"native_input: not sent (no configured model accepts {kind} input)"
                continue
            try:
                attachments.append(inputFileManager.toAttachment(filepath))
                notes[filepath] = (
                    f"native_input: this {kind} is attached to the message; "
                    "inspect it directly"
                )
            except Exception as e:
                notes[filepath] = f"native_input: not sent ({e})"
        return attachments, notes

    @staticmethod
    def extract(filepath: str) -> str:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        ext = path.suffix.lower()
        suffixes = [s.lower() for s in path.suffixes]
        if ext == ".pdf":
            return inputFileManager._extractPdf(filepath)
        elif ext == ".xlsx":
            return inputFileManager._extractXlsx(filepath)
        elif ext == ".docx":
            return inputFileManager._extractDocx(filepath)
        elif ext == ".pptx":
            return inputFileManager._extractPptx(filepath)
        elif ext in inputFileManager.IMAGE_EXTENSIONS:
            return inputFileManager._extractImageMetadata(filepath)
        elif ext in inputFileManager.AV_EXTENSIONS:
            return (
                f"[{'Audio' if guess_media_type(filepath).startswith('audio') else 'Video'}]\n"
                f"filename: {path.name}\nbytes: {path.stat().st_size}\n"
                "text_extraction: not available (no transcription is performed)"
            )
        elif ext in {".html", ".htm", ".xhtml"}:
            return inputFileManager._extractHtml(filepath)
        elif ext == ".zip":
            return inputFileManager._extractZip(filepath)
        elif ext in {".tar", ".tgz"} or suffixes[-2:] == [".tar", ".gz"]:
            return inputFileManager._extractTar(filepath)
        # Everything else (.txt, .md, source code, .json, .csv, .yaml, ...) is
        # read as plain text. _extractTxt falls back to latin-1, so it won't
        # crash even on non-UTF-8 text-like files fed in by mistake.
        return inputFileManager._extractTxt(filepath)

    @staticmethod
    def _extractTxt(filepath: str) -> str:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read()
        except UnicodeDecodeError:
            # latin-1 maps every byte, so this never raises and preserves
            # the original bytes rather than crashing on non-UTF-8 input.
            with open(filepath, "r", encoding="latin-1") as f:
                return f.read()

    @staticmethod
    def htmlToText(html: str) -> str:
        """Readable text of an HTML page.

        Scripts, styles and other non-content elements are dropped (they are
        often most of a page's bytes and none of its meaning). Headings become
        Markdown headings, table rows become ``a | b | c`` lines, links keep
        their target.
        """
        from html.parser import HTMLParser

        skip = {"script", "style", "noscript", "template", "svg", "head", "iframe", "object"}
        block = {
            "p", "div", "section", "article", "header", "footer", "nav", "aside", "main",
            "ul", "ol", "table", "tr", "br", "hr", "pre", "blockquote", "form", "figure",
            "h1", "h2", "h3", "h4", "h5", "h6", "li", "dt", "dd", "caption", "title",
        }
        void = {"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source", "wbr"}

        class _Text(HTMLParser):
            def __init__(self):
                super().__init__(convert_charrefs=True)
                self.out = []
                self.skipping = []
                self.href = []
                self.title = ""
                self.inTitle = False

            def handle_starttag(self, tag, attrs):
                if tag == "title" and not self.skipping[1:]:
                    self.inTitle = True
                    return
                if self.skipping or tag in skip:
                    if tag not in void:
                        self.skipping.append(tag)
                    return
                if tag in block:
                    self.out.append("\n")
                if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                    self.out.append("#" * int(tag[1]) + " ")
                elif tag == "li":
                    self.out.append("- ")
                elif tag in {"td", "th"}:
                    self.out.append(" | ")
                elif tag == "a":
                    self.href.append(dict(attrs).get("href") or "")
                elif tag == "img":
                    alt = dict(attrs).get("alt")
                    if alt:
                        self.out.append(f"[image: {alt}]")

            def handle_endtag(self, tag):
                if tag == "title":
                    self.inTitle = False
                if self.skipping:
                    if tag in self.skipping:
                        while self.skipping and self.skipping.pop() != tag:
                            pass
                    return
                if tag == "a" and self.href:
                    href = self.href.pop()
                    if href and not href.startswith(("#", "javascript:")):
                        self.out.append(f" ({href})")
                if tag in block:
                    self.out.append("\n")

            def handle_data(self, data):
                if self.inTitle:
                    self.title += data
                elif not self.skipping:
                    self.out.append(data)

        parser = _Text()
        try:
            parser.feed(html)
            parser.close()
        except Exception:
            return html
        lines = []
        for line in "".join(parser.out).split("\n"):
            line = " ".join(line.split()).lstrip("| ").rstrip() if "|" in line else " ".join(line.split())
            if line or (lines and lines[-1]):
                lines.append(line)
        # Keep list items and table rows together instead of one per paragraph.
        def _row(l):
            return l.startswith("- ") or " | " in l

        lines = [
            l for i, l in enumerate(lines)
            if l or not (0 < i < len(lines) - 1 and _row(lines[i - 1]) and _row(lines[i + 1]))
        ]
        text = "\n".join(lines).strip()
        title = " ".join(parser.title.split())
        if title:
            text = f"title: {title}\n\n{text}"
        # A page that is all script (or not HTML at all) keeps its raw form.
        return text if text.strip() else html

    @staticmethod
    def _extractHtml(filepath: str) -> str:
        return inputFileManager.htmlToText(inputFileManager._extractTxt(filepath))

    @staticmethod
    def _extractPdf(filepath: str) -> str:

        reader = PdfReader(filepath)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages.append(f"[Page {i + 1}]\n{text}")
        return "\n\n".join(pages) if pages else ""

    @staticmethod
    def _extractXlsx(filepath: str) -> str:

        wb = load_workbook(filepath, read_only=True, data_only=True)
        sheets = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = []
            for row in ws.iter_rows(values_only=True):
                cells = [str(cell) if cell is not None else "" for cell in row]
                if any(cells):
                    rows.append(", ".join(cells))
            if rows:
                sheets.append(f"[Sheet: {sheet_name}]\n" + "\n".join(rows))

        wb.close()
        return "\n\n".join(sheets) if sheets else ""

    @staticmethod
    def _extractDocx(filepath: str) -> str:

        doc = Document(filepath)
        parts = []

        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)

        for table in doc.tables:
            table_rows = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    table_rows.append(" | ".join(cells))
            if table_rows:
                parts.append("[Table]\n" + "\n".join(table_rows))

        return "\n\n".join(parts) if parts else ""

    @staticmethod
    def _extractPptx(filepath: str) -> str:
        prs = Presentation(filepath)
        slides = []

        for i, slide in enumerate(prs.slides):
            slide_parts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_parts.append(shape.text.strip())
            if slide_parts:
                slides.append(f"[Slide {i + 1}]\n" + "\n".join(slide_parts))

        return "\n\n".join(slides) if slides else ""

    @staticmethod
    def _extractImageMetadata(filepath: str) -> str:
        path = Path(filepath)
        ext = path.suffix.lower()
        size = path.stat().st_size
        dimensions = inputFileManager._readImageDimensions(filepath)
        dim_text = f"{dimensions[0]}x{dimensions[1]}" if dimensions else "unknown"
        return (
            f"[Image]\n"
            f"format: {ext.lstrip('.').upper()}\n"
            f"filename: {path.name}\n"
            f"bytes: {size}\n"
            f"dimensions: {dim_text}\n"
            "text_extraction: not available (no OCR is performed by inputFileManager)"
        )

    @staticmethod
    def _readImageDimensions(filepath: str) -> Optional[Tuple[int, int]]:
        dims = inputFileManager._readHeaderDimensions(filepath)
        if dims is None:
            # GIF / WebP / BMP / TIFF, or an unusual JPEG: ask Pillow if present.
            try:
                from PIL import Image

                with Image.open(filepath) as img:
                    return img.size
            except Exception:
                return None
        return dims

    @staticmethod
    def _readHeaderDimensions(filepath: str) -> Optional[Tuple[int, int]]:
        with open(filepath, "rb") as f:
            header = f.read(32)
            if header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) >= 24:
                return struct.unpack(">II", header[16:24])
            if header.startswith(b"\xff\xd8"):
                f.seek(2)
                while True:
                    marker_start = f.read(1)
                    if not marker_start:
                        return None
                    if marker_start != b"\xff":
                        continue
                    marker = f.read(1)
                    while marker == b"\xff":
                        marker = f.read(1)
                    if not marker or marker in {b"\xd8", b"\xd9"}:
                        continue
                    length_bytes = f.read(2)
                    if len(length_bytes) != 2:
                        return None
                    length = struct.unpack(">H", length_bytes)[0]
                    if marker in {b"\xc0", b"\xc1", b"\xc2", b"\xc3", b"\xc5", b"\xc6", b"\xc7", b"\xc9", b"\xca", b"\xcb", b"\xcd", b"\xce", b"\xcf"}:
                        data = f.read(5)
                        if len(data) != 5:
                            return None
                        height, width = struct.unpack(">HH", data[1:5])
                        return width, height
                    f.seek(max(length - 2, 0), os.SEEK_CUR)
        return None

    @staticmethod
    def _extractZip(filepath: str) -> str:
        with zipfile.ZipFile(filepath) as zf:
            entries = []
            total = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if len(entries) >= inputFileManager.MAX_ARCHIVE_MEMBERS:
                    entries.append("[Archive notice]\nmember limit reached; remaining files skipped")
                    break
                if info.file_size > inputFileManager.MAX_ARCHIVE_MEMBER_BYTES:
                    entries.append(f"[Archive member: {info.filename}]\nskipped: member too large ({info.file_size} bytes)")
                    continue
                total += info.file_size
                if total > inputFileManager.MAX_ARCHIVE_TOTAL_BYTES:
                    entries.append("[Archive notice]\ntotal extraction byte limit reached; remaining files skipped")
                    break
                data = zf.read(info)
                entries.append(inputFileManager._extractArchiveMember(info.filename, data))
            return "[Archive: zip]\n" + "\n\n".join(entries)

    @staticmethod
    def _extractTar(filepath: str) -> str:
        with tarfile.open(filepath) as tf:
            entries = []
            total = 0
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if len(entries) >= inputFileManager.MAX_ARCHIVE_MEMBERS:
                    entries.append("[Archive notice]\nmember limit reached; remaining files skipped")
                    break
                if member.size > inputFileManager.MAX_ARCHIVE_MEMBER_BYTES:
                    entries.append(f"[Archive member: {member.name}]\nskipped: member too large ({member.size} bytes)")
                    continue
                total += member.size
                if total > inputFileManager.MAX_ARCHIVE_TOTAL_BYTES:
                    entries.append("[Archive notice]\ntotal extraction byte limit reached; remaining files skipped")
                    break
                stream = tf.extractfile(member)
                if stream is None:
                    continue
                entries.append(inputFileManager._extractArchiveMember(member.name, stream.read()))
            suffixes = "".join(Path(filepath).suffixes[-2:]).lower()
            kind = "tar.gz" if suffixes == ".tar.gz" or Path(filepath).suffix.lower() == ".tgz" else "tar"
            return f"[Archive: {kind}]\n" + "\n\n".join(entries)

    @staticmethod
    def _extractArchiveMember(name: str, data: bytes) -> str:
        safe_name = name.replace("\\", "/")
        ext = Path(safe_name).suffix.lower()
        if ext not in inputFileManager.ARCHIVE_EXTRACT_EXTENSIONS:
            return f"[Archive member: {safe_name}]\nskipped: unsupported member type"
        try:
            text = inputFileManager._extractBytesWithSuffix(data, ext)
        except Exception as exc:
            return f"[Archive member: {safe_name}]\nskipped: extraction failed ({exc})"
        return f"[Archive member: {safe_name}]\n{text}"

    @staticmethod
    def _extractBytesWithSuffix(data: bytes, suffix: str) -> str:
        if suffix in {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".py", ".js", ".ts", ".html", ".css", ".xml"}:
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError:
                return data.decode("latin-1")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            if suffix == ".pdf":
                return inputFileManager._extractPdf(tmp_path)
            if suffix == ".xlsx":
                return inputFileManager._extractXlsx(tmp_path)
            if suffix == ".docx":
                return inputFileManager._extractDocx(tmp_path)
            if suffix == ".pptx":
                return inputFileManager._extractPptx(tmp_path)
            return ""
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    @staticmethod
    async def decompose(
        filepaths: list, countTokens: Callable[[str], int], notes: Optional[dict] = None
    ) -> tuple:
        parts = []
        for filepath in filepaths:
            text = await asyncio.to_thread(inputFileManager.extract, filepath)
            filename = os.path.basename(filepath)
            abspath = os.path.abspath(filepath)
            note = (notes or {}).get(filepath)
            if note:
                # The model sees the file itself, so the "no OCR" caveat of
                # the text route no longer applies.
                text = text.replace(
                    "text_extraction: not available (no OCR is performed by inputFileManager)",
                    "",
                ).rstrip()
                text = (text + "\n" + note).strip()
            parts.append(f"[{filename}] (path: {abspath})\n{text}")

        result = "[FILES]\n" + "\n\n".join(parts)
        token_count = countTokens(result)
        return result, token_count

    @staticmethod
    def decomposeSync(filepaths: list, countTokens: Callable[[str], int]) -> tuple:
        parts = []
        for filepath in filepaths:
            text = inputFileManager.extract(filepath)
            filename = os.path.basename(filepath)
            abspath = os.path.abspath(filepath)
            parts.append(f"[{filename}] (path: {abspath})\n{text}")

        result = "[FILES]\n" + "\n\n".join(parts)
        token_count = countTokens(result)
        return result, token_count