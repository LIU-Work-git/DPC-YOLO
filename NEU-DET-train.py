import warnings

warnings.filterwarnings("ignore")
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"E:\deeplearning\DPC-YOLO\DPC-YOLO.yaml")
    model.load(r"E:\deeplearning\DPC-YOLO\yolo11n.pt")  # 注释则不加载
    results = model.train(
        data=r"E:\deeplearning\YOLO-small\NEU-DET\NEU-DET.yaml",  # 旧 DW run 使用的数据副本
        epochs=300,  # 训练轮次总数
        batch=12,  # 批量大小，即单次输入多少图片训练
        imgsz=640,  # 训练图像尺寸
        workers=2,  # 加载数据的工作线程数
        device=0,  # 指定训练的计算设备，无nvidia显卡则改为 'cpu'
        optimizer="auto",  # 与旧 DW run 一致
        amp=True,  # True 或者 False, 解释为：自动混合精度(AMP) 训练
        cache=False,  # True 在内存中缓存数据集图像，服务器推荐开启
        resume=False,  # True 继续训练，False 重新训练
        patience=50,  # 与旧 DW run 一致
        cos_lr=False,  # 旧 DW run 使用线性衰减
        close_mosaic=10,
        seed=0,
        name="DPC-YOLO",
    )
