# val.py 修改
def validate(model, dataloader, device):
    # VisDrone評估指標
    stats = []
    
    # 針對小目標檢測的評估
    for batch_i, (img, targets, paths, shapes) in enumerate(dataloader):
        # ... 推理代碼 ...
        
        # VisDrone特別關注小目標的mAP
        # 可以增加針對不同尺度目標的評估
        
    # 計算各類別AP (10個類別)
    ap_class = compute_ap(tp, conf, pred_cls, target_cls)
    
    return mp, mr, map50, map, *(loss.cpu() / len(dataloader)).tolist()