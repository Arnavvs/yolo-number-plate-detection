"""Streamlit front end for the IURS YOLO video detector."""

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
    confidence = st.slider('Minimum confidence', 0.05, 0.95, 0.25, 0.05)
    is_file = mode in ('Demo clip', 'Video file')
    limit = st.number_input('Frame limit', min_value=0 if is_file else 1,
                            value=0 if is_file else 150, step=1,
                            help='For a video file, 0 processes the entire file.')

ready = bool(upload) if mode == 'Video file' else source is not None and source != ''
if st.button('Run detection', type='primary', disabled=not ready):
    st.session_state.pop('export', None)
    if mode == 'Network feed' and urlsplit(source).scheme.lower() not in FEED_SCHEMES:
        st.error('Enter an HTTP, HTTPS, RTSP, or RTMP video URL.')
        st.stop()
    preview = st.empty()
    progress = st.empty()

    def show_frame(frame, count, detections):
        if count == 1 or count % 5 == 0:
            preview.image(frame, channels='BGR')
            progress.text(f'{count:,} frames · {detections:,} boxes')

    try:
        with TemporaryDirectory() as folder:
            work = Path(folder)
            if mode == 'Video file':
                source = work / ('input' + Path(upload.name).suffix.lower())
                with source.open('wb') as handle:
                    shutil.copyfileobj(upload, handle)
            output = work / 'output'
            frames, boxes = detect_video(source, WEIGHTS, output, confidence=confidence,
                                         max_frames=int(limit) or None, preview=show_frame)
            archive = shutil.make_archive(str(work / 'detections'), 'zip', root_dir=output)
            st.session_state.export = (frames, boxes, (output / 'annotated.mp4').read_bytes(),
                                       Path(archive).read_bytes())
    except (OSError, RuntimeError, ValueError) as error:
        st.error(str(error))
    preview.empty()
    progress.empty()

if 'export' in st.session_state:
    frames, boxes, video, archive = st.session_state.export
    st.success(f'{frames:,} processed frames · {boxes:,} detected plates')
    st.video(video, format='video/mp4')
    st.download_button('Download frames, video and boxes', archive, 'plate-detections.zip', 'application/zip')
