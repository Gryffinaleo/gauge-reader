import os
import re

def search_torch_cuda_in_dir(root_dir):
    results = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith('.py'):
                continue
            filepath = os.path.join(dirpath, fname)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    for line_num, line in enumerate(f, 1):
                        if 'torch.cuda' in line:
                            results.append((filepath, line_num, line.strip()))
            except Exception as e:
                print(f"⚠️Cannot read {filepath}: {e}")
    return results

if __name__ == "__main__":
    import site
    # 自动定位 ultralytics 包的安装位置
    for path in site.getsitepackages():
        potential = os.path.join(path, 'ultralytics')
        if os.path.isdir(potential):
            ultralytics_dir = potential
            break
    else:
        # 如果上面没找到，尝试从环境变量或手动指定
        ultralytics_dir = input("Enter the absolute path of the ultralytics package: ").strip()
        if not os.path.isdir(ultralytics_dir):
            print("Invalid path. Please run again.")
            exit(1)

    print(f"🔍 Starting search in directory: {ultralytics_dir}")
    findings = search_torch_cuda_in_dir(ultralytics_dir)

    if not findings:
        print("✅ No 'torch.cuda' references found.")
    else:
        print(f"⚠️ Found {len(findings)} 'torch.cuda' references:")
        for filepath, line_num, line in findings:
            print(f"{filepath}:{line_num}  ->  {line}")

        # 可选：将结果保存到文件
        with open("cuda_usages.txt", "w", encoding="utf-8") as out:
            for filepath, line_num, line in findings:
                out.write(f"{filepath}:{line_num}  ->  {line}\n")
        print("📄Log saved to cuda_usages.txt")