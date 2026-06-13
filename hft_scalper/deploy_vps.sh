#!/bin/bash
# ============================================================
# VPS 部署脚本 — Ross Cameron HFT 剥头皮引擎
# 目标: 美国 VPS (推荐 AWS Lightsail / Vultr / DigitalOcean)
# 系统: Ubuntu 22.04+
# ============================================================

set -e

echo "============================================================"
echo "  Ross Cameron HFT Scalper — VPS 部署"
echo "============================================================"

# ============ 1. 系统更新 ============
echo "[1/7] 更新系统..."
sudo apt-get update -y
sudo apt-get upgrade -y

# ============ 2. 安装 Python 3.11+ ============
echo "[2/7] 安装 Python..."
sudo apt-get install -y python3 python3-pip python3-venv git

# ============ 3. 创建项目目录 ============
echo "[3/7] 创建项目目录..."
PROJECT_DIR="$HOME/quant-trading"
mkdir -p "$PROJECT_DIR"

# 如果从 Git 拉取（推荐）
# git clone <your-repo-url> "$PROJECT_DIR"

# 如果从本地上传:
# rsync -avz --exclude venv --exclude __pycache__ --exclude .git \
#   ~/quant-trading/ user@vps-ip:~/quant-trading/

# ============ 4. 创建虚拟环境 ============
echo "[4/7] 创建虚拟环境..."
cd "$PROJECT_DIR"
python3 -m venv venv
source venv/bin/activate

# ============ 5. 安装依赖 ============
echo "[5/7] 安装依赖..."
pip install --upgrade pip
pip install alpaca-py python-dotenv streamlit plotly pandas

# ============ 6. 配置环境变量 ============
echo "[6/7] 配置环境变量..."
if [ ! -f "$PROJECT_DIR/.env" ]; then
    echo "请创建 .env 文件:"
    echo "  cat > $PROJECT_DIR/.env << EOF"
    echo "  export ALPACA_API_KEY=\"your_api_key\""
    echo "  export ALPACA_SECRET_KEY=\"your_secret_key\""
    echo "  EOF"
    exit 1
fi

# 设置时区为美东
echo "设置时区为 America/New_York..."
sudo timedatectl set-timezone America/New_York

# ============ 7. 配置 systemd 服务 ============
echo "[7/7] 配置 systemd 服务..."

cat > /tmp/hft-scalper.service << EOF
[Unit]
Description=Ross Cameron HFT Scalper Engine
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$PROJECT_DIR
ExecStart=/bin/bash -c 'source $PROJECT_DIR/.env && source $PROJECT_DIR/venv/bin/activate && python -m hft_scalper.run'
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

# 环境变量
Environment=PYTHONUNBUFFERED=1
Environment=TZ=America/New_York

[Install]
WantedBy=multi-user.target
EOF

sudo cp /tmp/hft-scalper.service /etc/systemd/system/hft-scalper.service
sudo systemctl daemon-reload
sudo systemctl enable hft-scalper.service

# ============ Dashboard 服务 ============
cat > /tmp/hft-dashboard.service << EOF
[Unit]
Description=HFT Scalper Dashboard
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$PROJECT_DIR
ExecStart=/bin/bash -c 'source $PROJECT_DIR/venv/bin/activate && streamlit run hft_scalper/dashboard.py --server.port 8502 --server.address 0.0.0.0'
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

Environment=PYTHONUNBUFFERED=1
Environment=TZ=America/New_York

[Install]
WantedBy=multi-user.target
EOF

sudo cp /tmp/hft-dashboard.service /etc/systemd/system/hft-dashboard.service
sudo systemctl daemon-reload
sudo systemctl enable hft-dashboard.service

# ============ 完成 ============
echo ""
echo "============================================================"
echo "  部署完成！"
echo "============================================================"
echo ""
echo "启动引擎:"
echo "  sudo systemctl start hft-scalper"
echo ""
echo "启动仪表盘:"
echo "  sudo systemctl start hft-dashboard"
echo ""
echo "查看日志:"
echo "  sudo journalctl -u hft-scalper -f"
echo "  sudo journalctl -u hft-dashboard -f"
echo ""
echo "开机自启:"
echo "  sudo systemctl enable hft-scalper"
echo "  sudo systemctl enable hft-dashboard"
echo ""
echo "仪表盘地址: http://<VPS-IP>:8502"
echo ""
echo "推荐 VPS 配置:"
echo "  - 区域: 纽约 (us-east-1 / NYC)"
echo "  - 配置: 1 vCPU / 1GB RAM / $5-10/月"
echo "  - 推荐: AWS Lightsail, Vultr, DigitalOcean"
echo "============================================================"
