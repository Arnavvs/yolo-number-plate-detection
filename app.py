"""Streamlit front end for the IURS YOLO video detector."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import streamlit as st

from detector import FEED_SCHEMES, WEIGHTS, detect_video

st.set_page_config(page_title='YOLO11n Plate Detector', page_icon='🎥', layout='wide')
st.title('YOLO11n Plate Detector')
mode = st.radio('Source', ['Demo clip', 'Video file', 'Network feed', 'Camera on this computer'], horizontal=True)
if mode == 'Demo clip':
    source = Path(__file__).resolve().parent / 'samples' / 'plate-demo.mp4'
elif mode == 'Video file':
    upload = st.file_uploader('Video file', type=['mp4', 'mov', 'avi', 'mkv', 'webm'])
    source = None
elif mode == 'Network feed':
    source = st.text_input('Feed URL', placeholder='rtsp://camera.example/stream', type='password').strip()
else:
    source = int(st.number_input('Camera index', min_value=0, value=0, step=1))

with st.sidebar:
    tracking = st.checkbox('Track plates across frames', value=True)
    sample_fps = st.slider('Tracking sample FPS', 1, 15, 8, disabled=not tracking)
    confidence = st.slider('Minimum confidence for untracked boxes', 0.05, 0.95, 0.25, 0.05)
    limit = st.number_input('Frame limit', min_value=0, value=0, step=1,
                            help='0 continues until the video or camera feed ends.')

ready = bool(upload) if mode == 'Video file' else source is not None and source != ''
if st.button('Run detection', type='primary', disabled=not ready):
    st.session_state.pop('export', None)
    if mode == 'Network feed' and urlsplit(source).scheme.lower() not in FEED_SCHEMES:
        st.error('Enter an HTTP, HTTPS, RTSP, or RTMP video URL.')
        st.stop()
    preview = st.empty()
    progress = st.empty()
    tracking_progress = st.empty()
    live_crops = st.empty()

    def show_frame(frame, count, detections):
        if count == 1 or count % (2 if tracking else 5) == 0:
            preview.image(frame, channels='BGR')
            progress.text(f'{count:,} frames · {detections:,} boxes')

    recent_ids = []

    def update_tracking(book, changed):
        if not changed:
            return
        tracking_progress.metric('Unique tracks', len(book))
        for track_id in changed:
            if track_id in recent_ids:
                recent_ids.remove(track_id)
            recent_ids.append(track_id)
        del recent_ids[:-6]
        with live_crops.container():
            st.caption('Recently updated best crops')
            columns = st.columns(3)
            for index, track_id in enumerate(reversed(recent_ids)):
                best = book.tracks[track_id].best
                columns[index % 3].image((book.directory / best['filename']).read_bytes(),
                                         caption=f'ID {track_id} · {best["confidence"]:.0%}')

    try:
        with TemporaryDirectory() as folder:
            work = Path(folder)
            if mode == 'Video file':
                source = work / ('input' + Path(upload.name).suffix.lower())
                with source.open('wb') as handle:
                    shutil.copyfileobj(upload, handle)
            output = work / 'output'
            frames, boxes = detect_video(source, WEIGHTS, output, confidence=confidence,
                                         max_frames=int(limit) or None, preview=show_frame,
                                         tracking=tracking, sample_fps=sample_fps,
                                         track_progress=update_tracking)
            archive = shutil.make_archive(str(work / 'detections'), 'zip', root_dir=output)
            crops = []
            if tracking:
                directory = output / 'best_plates'
                for entry in json.loads((directory / 'tracks.json').read_text()):
                    crops.append((entry, (directory / entry['best']['filename']).read_bytes()))
            st.session_state.export = (frames, boxes, (output / 'annotated.mp4').read_bytes(),
                                       Path(archive).read_bytes(), crops if tracking else None)
    except (OSError, RuntimeError, ValueError) as error:
        st.error(str(error))
    preview.empty()
    progress.empty()
    tracking_progress.empty()
    live_crops.empty()

if 'export' in st.session_state:
    frames, boxes, video, archive, *extra = st.session_state.export
    crops = extra[0] if extra else None
    st.success(f'{frames:,} processed frames · {boxes:,} detected plates')
    st.video(video, format='video/mp4')
    st.download_button('Download frames, video and boxes', archive, 'plate-detections.zip', 'application/zip')

    if crops is not None:
        st.metric('Unique tracks', len(crops))
        if crops:
            st.subheader('Best plate per track')
            columns = st.columns(3)
            for index, (entry, jpeg) in enumerate(crops):
                confidence = entry['best']['confidence']
                columns[index % 3].image(jpeg, caption=f"ID {entry['track_id']} · {confidence:.0%} confidence"
                                                         f" · {entry['observations']} observations")
