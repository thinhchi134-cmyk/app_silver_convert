from pathlib import Path
from tempfile import TemporaryDirectory

PADDLE_DETECTOR = "PP-OCRv5_server_det"
PADDLE_RECOGNIZER = "latin_PP-OCRv5_mobile_rec"
# Bản server giữ đúng skeleton chữ nhưng mất dấu thanh; mobile thì ngược lại.
PADDLE_SERVER_REC = "PP-OCRv5_server_rec"


class PaddleReader:
    name = PADDLE_RECOGNIZER

    def __init__(self, device="cpu", rec_name=PADDLE_RECOGNIZER):
        self.name = rec_name
        # torch phải được nạp trước paddle: paddlepaddle-gpu và torch đều kèm
        # libiomp5md.dll; Windows chỉ load một bản theo tên trong tiến trình, nên nếu
        # paddle load trước thì torch sập WinError 127 khi nạp shm.dll.
        try:
            import torch  # noqa: F401
        except ImportError:
            pass
        if device == "gpu":
            import paddle

            if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
                raise RuntimeError(
                    "PaddleOCR GPU requires paddlepaddle-gpu and a visible NVIDIA GPU. "
                    "Use the GPU environment or select --ocr-device cpu."
                )
            try:
                probe = paddle.to_tensor([1.0], place=paddle.CUDAPlace(0))
                (probe + 1).numpy()
            except Exception as error:
                raise RuntimeError(f"PaddleOCR could not execute on CUDA device 0: {error}") from error
        from paddleocr import PaddleOCR
        from .ocr_router import TILE

        self.model = PaddleOCR(
            text_detection_model_name=PADDLE_DETECTOR,
            text_recognition_model_name=rec_name,
            text_det_limit_side_len=TILE,
            text_det_limit_type="max",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            device="gpu:0" if device == "gpu" else "cpu",
            enable_mkldnn=False,
        )

    def read(self, image):
        from .ocr_router import Reading

        # PNG giúp PaddleOCR xác định đúng thứ tự kênh màu.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "crop.png"
            image.save(path)
            for result in self.model.predict(str(path)):
                polygons = result.get("rec_polys")
                for index, (text, score, box) in enumerate(zip(
                    result["rec_texts"], result["rec_scores"], result["rec_boxes"], strict=True
                )):
                    polygon = None
                    if polygons is not None and len(polygons) == len(result["rec_boxes"]) and len(polygons[index]) == 4:
                        polygon = tuple((int(x), int(y)) for x, y in polygons[index])
                    yield Reading(text, float(score), tuple(map(int, box)), polygon)
