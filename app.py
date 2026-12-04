import io
import uuid
import zipfile
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException, Header
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageFilter

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

try:
    import yt_dlp
except ImportError:
    yt_dlp = None

try:
    import cv2
except ImportError:
    cv2 = None

app = FastAPI(title="GlassFlow Studio TMA")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
STORAGE_DIR = BASE_DIR / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

TASKS: Dict[str, Dict[str, Any]] = {}


def get_user_dir(user_id: str, category: str) -> Path:
    safe_id = "".join(c for c in user_id if c.isalnum()) or "guest"
    if category not in ("photos", "media", "downloads"):
        raise HTTPException(status_code=404, detail="Неверная категория")
    path = STORAGE_DIR / safe_id / category
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_task(title: str, icon: str) -> str:
    task_id = str(uuid.uuid4())[:8]
    TASKS[task_id] = {
        "id": task_id,
        "title": title,
        "icon": icon,
        "progress": 0,
        "status": "processing",
        "filename": None,
        "category": None,
        "error": None,
    }
    return task_id


def upscale_image_4k(input_path: Path, output_path: Path, scale: int = 2) -> None:
    model_file = BASE_DIR / f"EDSR_x{scale}.pb"
    if cv2 is not None and hasattr(cv2, "dnn_superres") and model_file.exists():
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(model_file))
        sr.setModel("edsr", scale)
        img = cv2.imread(str(input_path))
        result = sr.upsample(img)
        cv2.imwrite(str(output_path), result)
    else:
        with Image.open(input_path) as img:
            img = img.convert("RGB")
            new_size = (img.width * scale, img.height * scale)
            upscaled = img.resize(new_size, Image.Resampling.LANCZOS)
            upscaled = upscaled.filter(ImageFilter.UnsharpMask(radius=1.5, percent=135, threshold=3))
            upscaled.save(output_path, quality=95)


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    index_file = BASE_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>index.html не найден</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/music.mp3")
async def serve_music():
    music_file = BASE_DIR / "music.mp3"
    if not music_file.exists():
        raise HTTPException(status_code=404, detail="music.mp3 not found")
    return FileResponse(music_file, media_type="audio/mpeg")
@app.get("/logo.jpg")
async def serve_logo():
    return FileResponse(BASE_DIR / "logo.jpg")



@app.get("/api/tasks/{task_id}")
async def get_task_status(task_id: str):
    task = TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


@app.post("/api/convert/image")
async def convert_image(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    target_format: str = Form("WEBP"),
    quality: int = Form(90),
    upscale: int = Form(1),
    x_telegram_user_id: str = Header(default="guest"),
):
    task_id = create_task(
        f"{'Апскейл ' + str(upscale) + 'x' if upscale > 1 else 'Фото → ' + target_format.upper()}",
        "image",
    )
    raw_bytes = await file.read()
    orig_stem = Path(file.filename or "image").stem
    user_folder = get_user_dir(x_telegram_user_id, "photos")

    def process():
        tmp_in = user_folder / f"_tmp_{task_id}_{file.filename}"
        try:
            TASKS[task_id]["progress"] = 25
            tmp_in.write_bytes(raw_bytes)

            ext = target_format.lower().replace("jpeg", "jpg")
            out_name = f"{orig_stem}_{'4k_' if upscale > 1 else ''}{task_id}.{ext}"
            out_path = user_folder / out_name

            TASKS[task_id]["progress"] = 55
            if upscale in (2, 4):
                upscale_image_4k(tmp_in, out_path, scale=upscale)
            else:
                with Image.open(tmp_in) as img:
                    save_fmt = "JPEG" if ext == "jpg" else ext.upper()
                    if save_fmt in ("JPEG", "BMP", "ICO") and img.mode in ("RGBA", "P"):
                        img = img.convert("RGB")
                    save_kwargs = {}
                    if save_fmt in ("JPEG", "WEBP"):
                        save_kwargs["quality"] = max(10, min(100, quality))
                    img.save(out_path, format=save_fmt, **save_kwargs)

            TASKS[task_id].update({
                "progress": 100,
                "status": "done",
                "filename": out_name,
                "category": "photos",
            })
        except Exception as e:
            TASKS[task_id].update({"status": "error", "error": str(e)})
        finally:
            tmp_in.unlink(missing_ok=True)

    background_tasks.add_task(process)
    return {"task_id": task_id}


@app.post("/api/convert/media")
async def convert_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    target_format: str = Form("mp3"),
    bitrate: str = Form("192k"),
    x_telegram_user_id: str = Header(default="guest"),
):
    task_id = create_task(f"Аудио → {target_format.upper()}", "audio")
    raw_bytes = await file.read()
    orig_stem = Path(file.filename or "media").stem
    user_folder = get_user_dir(x_telegram_user_id, "media")

    def process():
        tmp_in = user_folder / f"_tmp_{task_id}_{file.filename}"
        try:
            tmp_in.write_bytes(raw_bytes)
            TASKS[task_id]["progress"] = 30

            ext = target_format.lower()
            out_name = f"{orig_stem}_{task_id}.{ext}"
            out_path = user_folder / out_name

            if not shutil.which("ffmpeg"):
                raise RuntimeError("FFmpeg не установлен на сервере.")

            cmd = ["ffmpeg", "-y", "-i", str(tmp_in), "-vn", "-b:a", bitrate, str(out_path)]
            TASKS[task_id]["progress"] = 65
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            TASKS[task_id].update({
                "progress": 100,
                "status": "done",
                "filename": out_name,
                "category": "media",
            })
        except Exception as e:
            TASKS[task_id].update({"status": "error", "error": str(e)})
        finally:
            tmp_in.unlink(missing_ok=True)

    background_tasks.add_task(process)
    return {"task_id": task_id}


@app.post("/api/download")
async def download_from_url(
    background_tasks: BackgroundTasks,
    url: str = Form(...),
    mode: str = Form("video_1080"),
    x_telegram_user_id: str = Header(default="guest"),
):
    if yt_dlp is None:
        raise HTTPException(status_code=500, detail="yt-dlp не установлен")

    label = "Аудио MP3" if mode == "audio_mp3" else ("Видео 4K" if mode == "video_4k" else "Видео 1080p")
    task_id = create_task(f"Загрузка ({label})", "download")
    user_folder = get_user_dir(x_telegram_user_id, "downloads")

    def process():
        downloaded_file: Optional[str] = None

        def hook(d):
            nonlocal downloaded_file
            if d["status"] == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 1
                pct = int(d.get("downloaded_bytes", 0) / total * 90)
                TASKS[task_id]["progress"] = max(5, min(95, pct))
            elif d["status"] == "finished":
                downloaded_file = Path(d["filename"]).name
                TASKS[task_id]["progress"] = 96

        ydl_opts: Dict[str, Any] = {
            "outtmpl": str(user_folder / f"%(title).60s_{task_id}.%(ext)s"),
            "progress_hooks": [hook],
            "quiet": True,
            "no_warnings": True,
        }

        if mode == "audio_mp3":
            ydl_opts["format"] = "bestaudio/best"
            ydl_opts["postprocessors"] = [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }]
        elif mode == "video_4k":
            ydl_opts["format"] = "bestvideo[height<=2160]+bestaudio/best"
            ydl_opts["merge_output_format"] = "mp4"
        else:
            ydl_opts["format"] = "bestvideo[height<=1080]+bestaudio/best"
            ydl_opts["merge_output_format"] = "mp4"

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            matches = list(user_folder.glob(f"*{task_id}*"))
            final_name = matches[0].name if matches else downloaded_file
            TASKS[task_id].update({
                "progress": 100,
                "status": "done",
                "filename": final_name,
                "category": "downloads",
            })
        except Exception as e:
            TASKS[task_id].update({"status": "error", "error": str(e)})

    background_tasks.add_task(process)
    return {"task_id": task_id}


@app.get("/api/files")
async def list_files(x_telegram_user_id: str = Header(default="guest")):
    result = {}
    for cat in ("photos", "media", "downloads"):
        folder = get_user_dir(x_telegram_user_id, cat)
        items = []
        for f in sorted(folder.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if f.is_file() and not f.name.startswith("_tmp_"):
                items.append({
                    "name": f.name,
                    "size_kb": round(f.stat().st_size / 1024, 1),
                    "ext": f.suffix.lstrip(".").upper(),
                    "url": f"/api/files/download/{cat}/{f.name}?uid={x_telegram_user_id}",
                })
        result[cat] = items
    return result


@app.get("/api/files/download/{category}/{filename}")
async def download_file(category: str, filename: str, uid: str = "guest"):
    folder = get_user_dir(uid, category).resolve()
    file_path = (folder / filename).resolve()
    if not file_path.exists() or file_path.parent != folder:
        raise HTTPException(status_code=404, detail="Файл не найден")
    return FileResponse(file_path, filename=filename)


@app.get("/api/files/zip/{category}")
async def download_zip(category: str, uid: str = "guest"):
    folder = get_user_dir(uid, category)
    files = [f for f in folder.iterdir() if f.is_file() and not f.name.startswith("_tmp_")]
    if not files:
        raise HTTPException(status_code=404, detail="Папка пуста")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, arcname=f.name)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={category}_archive.zip"},
    )
