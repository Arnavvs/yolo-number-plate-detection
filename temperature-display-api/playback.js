// Pass a playing HTMLVideoElement. The stream must permit canvas frame capture.
export async function cropClearestDisplay(video, {
    endpoint = "/v1/crop/best",
    frameCount = 5,
    intervalMs = 500,
    signal,
} = {}) {
    if (!Number.isInteger(frameCount) || frameCount < 2 || frameCount > 5) {
        throw new RangeError("Capture 2–5 frames.");
    }
    if (!Number.isFinite(intervalMs) || intervalMs < 100) {
        throw new RangeError("Capture interval must be at least 100 ms.");
    }

    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d");
    const frames = [];
    let lastTime = -1;

    for (let i = 0; i < frameCount; i += 1) {
        if (i > 0) {
            await new Promise(resolve => setTimeout(resolve, intervalMs));
        }
        signal?.throwIfAborted();
        if (video.paused || video.ended || video.readyState < 2 ||
            video.currentTime <= lastTime) {
            throw new Error("Playback must be moving while frames are captured.");
        }

        const scale = Math.min(1, Math.sqrt(4_194_304 / (video.videoWidth * video.videoHeight)));
        canvas.width = Math.floor(video.videoWidth * scale);
        canvas.height = Math.floor(video.videoHeight * scale);
        lastTime = video.currentTime;
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        const jpeg = canvas.toDataURL("image/jpeg", 0.90);
        frames.push({ content_type: "image/jpeg", data: jpeg.slice(jpeg.indexOf(",") + 1) });
    }

    const response = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frames }),
        signal,
    });
    if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.detail || `Crop request failed (HTTP ${response.status}).`);
    }

    const selectedIndex = response.headers.get("X-Selected-Frame-Index");
    return {
        crop: await response.blob(),
        selectedIndex: selectedIndex === null ? null : Number(selectedIndex),
    };
}
