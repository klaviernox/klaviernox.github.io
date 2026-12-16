---
title: DSH 0.3.0-rc.2 插件宿主变更与适配笔记
date: 2026-12-16
tags: [others]
categories: [Tutorial]
math: true
---


从 DSH `0.2.x` 升级至 `0.3.0-rc.2` 后，DeepSeek Harness Desktop 在 Electron 通信载体、连接鉴权和宿主服务边界上做了几项破坏性重构。本文只梳理与本地桥接插件（如 Amadeus）直接相关的 4 处变更及对应的可选适配方案。

<!--more-->


## 1. 桌面前端切至 `dsh-app://app/`，插件路由改走 `connection.fetch.register`

### 变更内容
- **0.2.x**：Desktop 前端运行在本地回环 `http://127.0.0.1:<port>/`，插件通过 `ctx.webServer.register({ kind: 'exact', path })` 注册的任意自定义路径均可直接 `fetch`。
- **0.3.0-rc.2**：Electron 渲染进程改由自定义协议 `dsh-app://app/` 加载，浏览器请求统一经 `/api` 共享通道转发。直接挂载在 `ctx.webServer` 上的自定义路由不会命中该通道，前端请求会直接返回 `400 Bad Request`；同时写请求的 `Origin` 头变为 `dsh-app://app`。
- 官方在 `@deepseek-ai/dsh-client-connection` 中提供了标准扩展点：
  ```ts
  ctx.connection.fetch.register({
    path: '/api/<namespace>/<endpoint>',
    methods: ['GET', 'POST'],
    requestBody: 'buffered',
    fetch: (request: Request) => Promise<Response>,
  });
  ```
  该通道由宿主统一完成 Host/Origin 信任围栏、Cookie 认证以及 `owner` 权限校验。

### 可选修改方法
- **方案 A（推荐，兼容 0.2.x 与 0.3.0+）**：
  - 将前端接口路径统一规范为 `/api/<namespace>/*`，请求带上 `credentials: 'same-origin'`；
  - 服务端优先判断 `typeof ctx.connection.fetch?.register === 'function'`，存在时**仅**通过 `connection.fetch.register` 注册（避免与 `webServer.register` 重复注册导致路由冲突），不存在时回退至 `ctx.webServer.register`；
  - 写操作 CSRF 校验放行 `Origin === 'dsh-app://app'` 与回环 `webServer.getOrigin()`。
- **方案 B（仅面向 0.3.0+）**：
  - 移除 `webServer` 路由注册逻辑，所有设置、诊断与控制面接口全部收口到 `ctx.connection.fetch.register`。



## 2. `ctx.connection.authenticatedUrl()` 移除，改由 `webserver/entry-url` 事件提供

### 变更内容
- **0.2.x**：插件在拉起独立子进程（如桥接进程）时，直接调用 `ctx.connection.authenticatedUrl(origin)` 获取附带启动令牌（`?token=...`）的回环地址。
- **0.3.0-rc.2**：令牌签发与浏览器登录逻辑从 `client-connection` 拆出到独立插件 `@deepseek-ai/dsh-host-authentication-token`，`ctx.connection.authenticatedUrl` 被移除。宿主改为通过 Cordis 的 `emit` 事件 `'webserver/entry-url'` 收集带凭据的入口 URL：
  ```ts
  const entries: Array<{ label?: string; url: string; open?: boolean }> = [];
  ctx.emit('webserver/entry-url', origin, entries);
  ```

### 可选修改方法
- **方案 A（推荐，兼容 0.2.x 与 0.3.0+）**：
  - 优先调用 `ctx.connection.authenticatedUrl?.(origin)`；
  - 若该方法不存在，触发 `ctx.emit('webserver/entry-url', origin, entries)`，从 `entries` 中选取包含 `token` 查询参数的回环地址作为子进程启动地址。
- **方案 B（架构演进，消除跨进程 Cookie 交换）**：
  - 若不再需要将桥接与宿主拆成两个进程，可在宿主进程内直接通过 `ctx.connection.createPeer()` 与 `ctx.sessions` / `ctx.sessionController` 交互，跳过 HTTP launch-token 鉴权流程。



## 3. `ctx.connection.requestRejection()` 移除，鉴权收口至 `connection.admit()` 与 `connection.fetch`

### 变更内容
- **0.2.x**：挂在 `ctx.webServer.register` 上的内部确认接口（如 `POST /amadeus/session`）常调用 `ctx.connection.requestRejection(req)` 复用宿主鉴权。
- **0.3.0-rc.2**：`HostConnectionHandle` 移除了 `requestRejection`，对外仅保留 `admit(request)`（返回 `{ peer } | { rejection: 401 | 403 | 503 }`）；官方更推荐将内部 HTTP 确认端点同样迁移至 `ctx.connection.fetch.register('/api/...')`，由宿主在进入业务 handler 前直接完成认证与 `owner` 校验。

### 可选修改方法
- **方案 A（推荐，兼容 0.2.x 与 0.3.0+）**：
  - 服务端在存在 `ctx.connection.fetch?.register` 时注册 `POST /api/<namespace>/session`，同时保留旧 `webServer` 路由用于 `0.2.x` 回退（旧路由内改用 `ctx.connection.admit(req)` 校验 `peer.principal.kind === 'owner'`）；
  - 客户端优先请求 `/api/<namespace>/session`，收到非 JSON 的 `404` 时自动回退到旧路径。
- **方案 B（仅面向 0.3.0+）**：
  - 直接删除旧 `webServer` 路由，只保留 `connection.fetch.register` 挂载的 `/api/...` 端点。



## 4. Electron 宿主下 `fork` 子进程的运行模式

### 变更内容
- Desktop 宿主进程由 Electron 可执行文件（`DeepSeek Harness.exe`）承载。当插件通过 `child_process.fork(entry, args, { execPath: process.execPath })` 启动独立桥接子进程时，若环境变量未显式携带 `ELECTRON_RUN_AS_NODE=1`，子进程可能无法按纯 Node 运行时启动。

### 可选修改方法
- **方案 A（推荐）**：在 `fork()` 的 `env` 选项中显式注入 `{ ...process.env, ELECTRON_RUN_AS_NODE: '1' }`。
- **方案 B**：在插件配置中允许指定外部独立的 `node` 可执行文件路径作为 `execPath`。



## 适配对照速查

| 受影响能力           | DSH 0.2.x                                   | DSH 0.3.0-rc.2                                               | 建议策略                                  |
| :------------------- | :------------------------------------------ | :----------------------------------------------------------- | :---------------------------------------- |
| 前端设置 / 管理 API  | `ctx.webServer.register('/...')`            | `ctx.connection.fetch.register('/api/...')`                  | 按能力探测二选一，避免同路径双注册        |
| 前端 CSRF `Origin`   | `ctx.webServer.getOrigin()`                 | `dsh-app://app`                                              | 同时放行两者 + 自定义请求头校验           |
| 子进程启动令牌 URL   | `ctx.connection.authenticatedUrl(origin)`   | `ctx.emit('webserver/entry-url', origin, entries)`           | 方法存在则调用，否则走事件收集            |
| 内部会话确认路由     | `webServer` + `connection.requestRejection` | `connection.fetch.register('/api/...')` / `connection.admit` | 优先 `/api/...`，客户端对非 JSON 404 回退 |
| 宿主拉起 Node 子进程 | 隐式继承环境                                | 需确保 `ELECTRON_RUN_AS_NODE=1`                              | `fork()` 显式注入环境变量                 |



