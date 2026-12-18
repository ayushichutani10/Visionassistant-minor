"""Strict, bounded body parsing for the agent routes only."""

import json
import re
from io import BytesIO

from pydantic import ValidationError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .api_models import TurnRequest

MIB = 1024 * 1024


class Problem(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status = status
        self.code = code


class AgentForm(MultiPartParser):
    # No disk rollover. The entire request is already capped by limited().
    spool_max_size = 11 * MIB
    complete = False
    header_bytes = 0

    def _count(self, size):
        self.header_bytes += size
        if self.header_bytes > 16384:
            raise MultiPartException("Headers too large")

    def on_header_field(self, data, start, end):
        self._count(end - start)
        super().on_header_field(data, start, end)

    def on_header_value(self, data, start, end):
        self._count(end - start)
        super().on_header_value(data, start, end)

    def on_headers_finished(self):
        names = [name for name, _ in self._current_part.item_headers]
        if len(names) != len(set(names)):
            raise MultiPartException("Duplicate part headers")
        disposition = self._current_part.content_disposition or b""
        if (disposition.partition(b";")[0].strip().lower() != b"form-data"
                or len(re.findall(rb";\s*name\s*=", disposition, re.I)) != 1
                or len(re.findall(rb";\s*filename\s*=", disposition, re.I)) > 1):
            raise MultiPartException("Invalid disposition")
        super().on_headers_finished()

    def on_part_end(self):
        if self._current_part.file is None:
            # Starlette otherwise falls back to Latin-1 on malformed UTF-8.
            self._current_part.data.decode("utf-8")
        super().on_part_end()

    def on_end(self):
        self.complete = True


async def limited(request, maximum):
    length = request.headers.get("content-length")
    if length is not None:
        if not re.fullmatch(r"[0-9]{1,16}", length):
            raise Problem(400, "invalid_request")
        if int(length) > maximum:
            raise Problem(413, "too_large")
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > maximum:
            raise Problem(413, "too_large")
        yield chunk
    if length is not None and size != int(length):
        raise Problem(400, "invalid_request")


def unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise Problem(400, "duplicate_field")
        result[key] = value
    return result


async def read_turn(request, upload: bool):
    content = request.headers.get("content-type", "")
    media = content.partition(";")[0].strip().lower()
    if media != ("multipart/form-data" if upload else "application/json"):
        raise Problem(415, "media_type")
    parser = None
    try:
        if upload:
            maximum = min(10 * MIB, request.app.state.settings.max_upload_bytes)
            if len(content) > 256 or not re.fullmatch(
                    r'multipart/form-data;\s*boundary=(?:"[A-Za-z0-9+._=-]{1,70}"|[A-Za-z0-9+._=-]{1,70})',
                    content, re.I):
                raise Problem(400, "invalid_multipart")
            parser = AgentForm(request.headers, limited(request, maximum + 32768),
                               max_files=1, max_fields=7, max_part_size=8192)
            form = await parser.parse()
            if not parser.complete:
                raise Problem(400, "invalid_multipart")
            fields = unique(form.multi_items())
            image = fields.pop("image", None)
            if image is None:
                raise Problem(422, "missing_image")
            if not isinstance(image, UploadFile) or not all(isinstance(v, str) for v in fields.values()):
                raise Problem(422, "invalid_request")
            if image.size > maximum:
                raise Problem(413, "too_large")
            revision = fields.get("expected_revision", "")
            if not re.fullmatch(r"[0-9]{1,16}", revision):
                raise Problem(422, "invalid_request")
            fields["expected_revision"] = int(revision)
        else:
            body = bytearray()
            async for chunk in limited(request, 16384):
                body.extend(chunk)
            fields = json.loads(body.decode("utf-8"), object_pairs_hook=unique)
        data = TurnRequest.model_validate(fields)
        if data.session_id != request.state.sid:
            raise Problem(401, "inaccessible")
        return data, BytesIO(await image.read()) if upload else None
    except ValidationError:
        raise Problem(422, "invalid_request") from None
    except (MultiPartException, ValueError, RecursionError):
        raise Problem(400, "invalid_request") from None
    finally:
        if parser is not None:
            # A truncated final file may never be added to the returned FormData.
            for stream in parser._files_to_close_on_error:
                stream.close()
