# CompCRC

## 开发时从这里读取

1. [AGENTS.md](AGENTS.md)：开发规范，每次开发前读取。
2. [TASKS.md](TASKS.md)：当前任务、模块顺序与详细计划入口。
3. [TASKS_ARCHIVE.md](TASKS_ARCHIVE.md)：已完成交付及验证边界。
4. [DEVELOPMENT_PROGRESS.md](DEVELOPMENT_PROGRESS.md)：自测与用户验收两列进度。
5. 当前模块的 [tasks/](tasks/00_计划总则.md) 计划及相关设计文档；一次只推进当前模块。

## 文件分类

| 位置 | 用途 |
| --- | --- |
| 根目录上述文件 | 开发入口、规范、计划、归档、进度 |
| [docs/design/](docs/design/README.md) | 算法主文档、实验设计、主流程图 |
| [docs/development/](docs/development/CRC开发指导.md) | CRC开发指导 |
| [docs/crc.md](docs/crc.md) | 当前CRC公共接口说明 |
| [tasks/](tasks/00_计划总则.md) | 各模块详细开发计划 |
| src/compcrc/ | 当前CRC实现与后续新框架 |
| src/service/ | 保留复用的模型服务 |
| config/compcrc/ | 新框架模型注册与后续实验配置 |
| config/serviceinfo.json、serviceidmap.json | 当前保留的共享服务配置 |
| [legacy/](legacy/README.md) | 收纳的旧代码及旧提示词，按Task选取思路或迁移必要实现 |
| data/、cache/ | 原始数据和缓存，不随代码分类移动 |
| tests/ | 本地回归测试，Git忽略 |

旧代码收纳不等于CMP-33最终退役，也不构成已通过验收的新实现。当前仍从CMP-A开始，逐模块开发、自测、用户验收。三个同名数据集新入口尚未实现。
