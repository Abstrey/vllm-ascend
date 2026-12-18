# GLM-5.3 A5 · 1P1D · 1M

两台 x86_64 Ascend A5，每台 16 卡。Prefill PP4 × PCP4 × TP1，层切分 18/20/20/20。Decode DP8 × TP2，EP16，每副本 6 序列，最大长度 1,048,576。使用与实测一致的 GLM-5.3 W4A4C8 MXFP4 权重。准备好驱动、固件、Docker、Compose、Python 3.11+、systemd、双机业务和 RDMA 网络。确认设备空闲、端口可用、内存及 2 MiB 大页充足。不要在生产服务运行时执行启动步骤。

## 获取依赖

从本分支仓库根目录运行。下载机需要 gh 登录，并有 [private-deps 的读取权限](https://github.com/Abstrey/private-deps/releases/tag/glm53-a5-1218)。目录放在仓库外，勿提交凭据、权重或私有依赖。

```bash
export KIT=/srv/glm53/assets
python3 deploy/glm53-a5/deps.py fetch both "$KIT"
```

将本仓库和下载目录复制到两台机器。也可以分别用 p 或 d 代替 both，按角色下载。A5 安装阶段可断网。每台机器需要预先准备同一官方镜像。联网时可执行

```bash
image=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5
docker pull "$image"
test "$(docker image inspect "$image" -f '{{.Id}}')" = sha256:8c9baa0828766544ce5b870c5915d92c6ff9f7081401c9d2448b52cff776fc8b || exit 1
```

两台机器分别执行以下命令。将 ROLE 设为 p 或 d，使用新的工作目录。脚本先校验私有文件的 SHA-256 再解包。

```bash
set -euo pipefail
export ROLE=p    # Decode 机改为 d
export KIT=/srv/glm53/assets
export PKG=/srv/glm53/package-$ROLE
export RUN=/srv/glm53/run-$ROLE
python3 deploy/glm53-a5/deps.py unpack "$ROLE" "$KIT" --dest "$PKG"
```

## HiSparse C1 · Host RDMA

配套 [vLLM f9169fb4](https://github.com/Abstrey/vllm/tree/glm53-a5-hisparse-c1-1p1d-1m) 和 vllm-ascend a2089790。此安装路径使用已验证的运行时快照和启动补丁，保留原始基础提交标签。源码分支供审阅与开发，本地源码编辑不自动进入快照。SDK、Wheel、预编译算子与 Git bundle 均从私有 Release 获取。不要重复叠加源码补丁。

两端在各自的机器上安装。已存在同名标签时会退出，勿覆盖旧镜像。记录两台机器的完整镜像 ID。

```bash
bash "$PKG/build/install.sh" "$ROLE"
docker image inspect "glm53-c1-lite:$ROLE" -f '{{.Id}}'
```

两端都要填写同一组镜像 ID、业务 IP、RDMA IP，以及本机模型目录、网卡。以下环境变量须先赋真实值。脚本会检查本机内存、NUMA 大页与权重索引。P 和 D 启动器会尝试预留大页，分别每 NUMA 节点 75,776 和 240,640 页。仅在专用节点运行。

```bash
python3 "$PKG/prepare.py" h18 "$RUN" --p "$P_IP" --d "$D_IP" --pr "$P_RDMA" --dr "$D_RDMA" --nic "$NIC" --model "$MODEL_DIR" --pimage "$P_IMAGE_ID" --dimage "$D_IMAGE_ID"
cd "$RUN"
sha256sum --quiet -c RUN.sha256
start_unit() { systemd-run --unit="glm53-c1-$1" -p MemoryMax=768M -p MemorySwapMax=0 -p CPUQuota=200% -p TasksMax=128 bash "$RUN/$2" "${@:3}"; }
```

1. 在 P 机运行 `start_unit meta meta/tools/start_p_pool_meta.sh`。确认 15010、16010、18010 和 Meta 服务可用。
2. 在 P 机运行 `start_unit p P/prefill/run_on_node.sh`，在 D 机运行 `start_unit d D/decode/run_on_node.sh`。用 journalctl 查看相应单元日志。
3. 在 P 机执行 `bash check.sh all` 检查两端健康。通过后执行 `start_unit proxy proxy/run_proxy.sh 19527`，就绪后运行 `bash check.sh proxy` 验证代理和可读回复。另核对 D 日志中的 HISPARSE_C1_BACKGROUND_ACTIVE 及 EP16 初始化，短请求不能覆盖长上下文恢复。
4. 停机前排空请求，按 proxy、d、p、meta 顺序在对应机器停止本次创建的 glm53-c1-* 单元。
