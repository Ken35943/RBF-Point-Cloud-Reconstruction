import numpy as np

def load_points_from_file(filepath):
    """
    อ่านไฟล์ 3D Point Cloud (.xyz, .txt, .pts) เข้ามาในระบบ
    คาดหวังไฟล์ที่มีตัวเลข 3 คอลัมน์ (X, Y, Z) แบ่งด้วยช่องว่าง
    
    Returns:
        points (list of tuples): รายการพิกัด [(x, y, z), ...]
    """
    points = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        x, y, z = map(float, parts[:3])
                        points.append((x, y, z))
                    except ValueError:
                        pass # ข้ามบรรทัดที่เป็นข้อความอักษร
    return points
