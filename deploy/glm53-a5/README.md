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

## 普通 SFA · AscendDirect

对应 vllm-ascend 351396af 和官方镜像内的 [vLLM 62d4bc3c](https://github.com/Abstrey/vllm/tree/glm53-a5-sfa-1p1d-1m)。使用 1216 版 MemCache/MemFabric，另从 C1 ZIP 只提取与两台实测主机相同的 xscale RDMA 库和驱动描述。加载原包的 MultiConnector，不打开 DCP 或 HiSparse。不要执行解压包中原来的双 P 命令。

```bash
cp "$PKG/site.example.json" "$PKG/site.json"
```

编辑 site.json 两端的 api_ip、rdma_ip、gloo_if、hccl_if，填入本机已有的 model、pool、compiler_cache 绝对路径。脚本从当前检出目录挂载 vllm-ascend，自动填写 xscale 路径。两端分别执行

```bash
python3 deploy/glm53-a5/sfa.py "$ROLE" "$PKG" "$PKG/site.json" "$RUN"
up() { docker compose -f "$RUN/$1/docker-compose.json" up -d --no-build --pull never; }
```

1. P 机运行 `up meta`，确认元数据服务就绪后运行 `up p0`。P 使用全部 16 卡，容器上限 420 GiB。
2. D 机运行 `up decode`，容器上限 640 GiB。等待静态算子编译与图捕获完成。
3. P 机设置 P 和 D 的业务 IP，在同一 shell 运行

```bash
P=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["nodes"]["p"]["api_ip"])' "$PKG/site.json")
D=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["nodes"]["d"]["api_ip"])' "$PKG/site.json")
for endpoint in "$P:8230" "$D:8440"; do
  curl -fsS "http://$endpoint/v1/models" | python3 -c 'import sys,json; m=json.load(sys.stdin)["data"][0];assert m["id"]=="glm" and m["max_model_len"]==1048576'
done
up proxy
```

等待代理就绪后运行

```bash
curl -fsS "http://$P:8152/healthcheck"
curl -fsS "http://$P:8152/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"glm","messages":[{"role":"user","content":"只回答数字，2+3等于多少？"}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}' | python3 -c 'import sys,json;s=json.load(sys.stdin)["choices"][0]["message"]["content"];print(s);assert "5" in s and "�" not in s'
```

停机前排空请求，按 proxy、decode、p0、meta 顺序在对应机器对当前 RUN 下的 Compose 文件执行 stop。
