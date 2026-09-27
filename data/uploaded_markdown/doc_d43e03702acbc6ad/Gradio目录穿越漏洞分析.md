# Gradio 文件上传与文件访问中的目录穿越漏洞分析

## 1. 分析范围

本次审计聚焦 Gradio 中两个关联能力：

- 接收前端上传文件，并保存到服务端临时目录。
- 允许前端通过 `/file=` 路由再次访问服务端文件。

相关源码主要位于：

- `gradio/routes.py`
- `gradio/route_utils.py`
- `gradio/utils.py`
- `gradio/processing_utils.py`
- `gradio/static_server.py`

当前工作树已经包含多轮修复，因此本文会同时说明“现有源码中的关键接口”和“历史脆弱逻辑为什么能造成任意文件读取”。

## 2. 关键接口定位

### 2.1 文件上传接口

主服务路由定义在 `gradio/routes.py`：

```python
@router.post("/upload", dependencies=[Depends(login_check)])
async def upload_file(...):
    output_files, files_to_copy, locations = await upload_fn(
        request,
        app.uploaded_file_dir,
        ...
    )
    blocks.upload_file_set.update(output_files)
    return output_files
```

在当前源码中，该接口位于 `gradio/routes.py:2091` 附近。它调用 `route_utils.upload_fn()`，把文件保存到 `app.uploaded_file_dir`，并将保存后的服务端路径返回给前端。

多进程静态服务模式下也有同类接口，位于 `gradio/static_server.py:98` 附近：

```python
@app.post("/gradio_api/upload")
@app.post("/upload")
async def upload_file(...):
    output_files, _, _ = await upload_fn(...)
    return output_files
```

实际保存逻辑在 `gradio/route_utils.py:1545` 附近：

```python
async def upload_fn(...):
    ...
    for temp_file in form.getlist("files"):
        ...
        file_name = Path(temp_file.filename).name
        name = client_utils.strip_invalid_filename_characters(file_name)
        directory = Path(upload_dir) / temp_file.sha.hexdigest()
        dest = utils.safe_join(DeveloperPath(str(directory)), UserProvidedPath(name))
        os.rename(temp_file.file.name, dest)
        output_files.append(dest)
```

当前实现有两层防护：

- `Path(temp_file.filename).name` 去掉客户端文件名中的目录分量。
- `utils.safe_join()` 拒绝绝对路径、`..`、反斜杠等逃逸形式。

这说明当前版本已经意识到“上传文件名不能被当作可信路径”。

### 2.2 文件访问接口

主服务文件访问路由定义在 `gradio/routes.py:1329` 附近：

```python
@router.head("/file={path_or_url:path}", dependencies=[Depends(login_check)])
@router.get("/file={path_or_url:path}", dependencies=[Depends(login_check)])
async def file(path_or_url: str, request: fastapi.Request):
    if client_utils.is_http_url_like(path_or_url):
        return await secure_url_stream_response(path_or_url, request)
    blocks = app.get_blocks()
    return file_fetch(path_or_url, request, blocks, app.uploaded_file_dir)
```

兼容旧格式的 `/file/{path:path}` 会直接转调该函数。

多进程静态服务中也有同类路由，位于 `gradio/static_server.py:87` 附近。

实际本地文件读取逻辑在 `gradio/route_utils.py:1475` 附近：

```python
def file_fetch(path_or_url, request, blocks_or_config, upload_dir):
    if starts_with_protocol(path_or_url):
        raise HTTPException(403, ...)

    abs_path = utils.abspath(path_or_url)
    if abs_path.is_dir() or not abs_path.exists():
        raise HTTPException(403, ...)

    allowed, reason = utils.is_allowed_file(
        abs_path,
        blocked_paths=blocks_or_config.blocked_paths,
        allowed_paths=blocks_or_config.allowed_paths + _StaticFiles.all_paths,
        created_paths=[upload_dir, str(utils.get_cache_folder())],
    )
    if not allowed:
        raise HTTPException(403, ...)

    return FileResponse(abs_path, ...)
```

当前版本不再简单判断字符串前缀，而是统一走 `utils.is_allowed_file()`。

### 2.3 路径判断函数

当前关键判断函数在 `gradio/utils.py`：

```python
def is_in_or_equal(path_1, path_2) -> bool:
    path_1, path_2 = abspath(path_1).resolve(), abspath(path_2).resolve()
    try:
        path_1.relative_to(path_2)
        return True
    except ValueError:
        return False
```

```python
def is_allowed_file(path, blocked_paths, allowed_paths, created_paths):
    if any(is_in_or_equal(path, blocked_path) for blocked_path in blocked_paths):
        return False, "in_blocklist"
    if any(is_in_or_equal(path, allowed_path) for allowed_path in allowed_paths):
        return True, "allowed"
    if any(is_in_or_equal(path, created_path) for created_path in created_paths):
        return True, "created"
    return False, "not_created_or_allowed"
```

当前实现会先 `resolve()` 规范化路径，再判断目标文件是否真实位于允许目录、上传目录或缓存目录内。

## 3. 漏洞链条

历史漏洞的核心链条如下：

1. 攻击者通过 `/gradio_api/upload` 上传任意文件。
2. 服务端返回上传文件保存路径，例如：

   ```text
   /tmp/gradio/<sha256>/a.txt
   ```

3. 攻击者由此得知可被 `/file=` 信任的上传根目录和子目录结构。
4. 攻击者构造带 `..` 的 `/file=` 路径，例如：

   ```text
   /gradio_api/file=/tmp/gradio/<sha256>/../../../etc/passwd
   ```

5. 脆弱版本中的访问控制把该路径误判为“位于上传目录内”。
6. 最终 `FileResponse` 打开的是真实文件系统路径，`..` 被操作系统解释后指向 `/etc/passwd` 等任意目标文件。

因此，上传接口本身不一定直接写出任意路径；它更关键的作用是暴露和确认“服务端认为可信的 uploaded_file_dir”。真正的任意文件读取发生在 `/file=` 文件访问接口。

## 4. 根本原因

漏洞根因是“访问控制判断使用了未规范化的路径语义”。

历史版本中 `/file=` 路由大致采用如下判断：

```python
abs_path = utils.abspath(path_or_url)
was_uploaded = utils.abspath(app.uploaded_file_dir) in abs_path.parents

if in_app_dir or created_by_app or in_allowlist or was_uploaded:
    return FileResponse(abs_path)
```

这里的问题有两个：

- `abs_path.parents` 是路径对象的词法父级判断，不能证明最终解析后的真实路径仍位于上传目录内。
- 旧版 `abspath()` 对绝对路径不会消解 `..`，例如 `/tmp/gradio/x/../../../etc/passwd` 仍保留 `..` 分量参与访问控制判断。

结果是：一个路径字符串在“检查阶段”看起来包含 `/tmp/gradio` 父目录，但在“打开阶段”会被文件系统解析到上传目录之外。

这就是典型的路径规范化不一致问题：检查时使用未规范化路径，使用时由底层文件系统规范化路径。

## 5. 为什么会导致任意文件读取

`/file=` 路由的设计目标是把服务端文件返回给浏览器。只要访问控制通过，代码最终会执行：

```python
return FileResponse(abs_path, ...)
```

`FileResponse` 会读取 `abs_path` 指向的本地文件并写入 HTTP 响应。若 `abs_path` 中包含 `..`，操作系统打开文件时会按真实路径解析。例如：

```text
/tmp/gradio/<sha256>/../../../etc/passwd
```

在 Linux 上会被解析为：

```text
/etc/passwd
```

如果 Gradio 进程对目标文件有读取权限，攻击者即可通过 HTTP 响应获取文件内容。因此漏洞影响不只是访问上传文件，而是读取服务端进程权限范围内的任意可读文件。

## 6. PoC 构造思路

PoC 可按以下步骤构造：

1. 启动一个普通 Gradio 应用，确保外部可访问 `/gradio_api/upload` 和 `/gradio_api/file=`。
2. 使用 multipart/form-data 向 `/gradio_api/upload` 上传一个普通文本文件。
3. 从响应 JSON 中取得服务端保存路径，例如：

   ```json
   ["/tmp/gradio/2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824/a.txt"]
   ```

4. 以返回路径为基准，拼接足够多的 `../` 跳出上传目录。
5. 请求 `/gradio_api/file=<payload>`，目标可以选择实验环境中的可读文件，例如 Linux 下的 `/etc/passwd`，Windows 下可选择应用进程有权限读取的测试文件。

示例形态：

```text
GET /gradio_api/file=/tmp/gradio/<sha256>/../../../etc/passwd
```

如果目标是 Windows，需要结合盘符、路径分隔符、URL 编码和 Gradio 当时版本的路径处理差异调整 payload。

## 7. 当前源码中的修复点

当前代码中可以看到几类修复：

- 上传文件名处理：`upload_fn()` 使用 `Path(filename).name` 和 `strip_invalid_filename_characters()`，避免客户端提供的文件名携带目录分量。
- 上传目标拼接：`upload_fn()` 使用 `utils.safe_join()`，拒绝绝对路径、`..`、平台相关分隔符等逃逸形式。
- 文件访问判断：`file_fetch()` 统一调用 `utils.is_allowed_file()`。
- 目录归属判断：`is_in_or_equal()` 会对待检查路径和基准目录执行 `resolve()`，再用 `relative_to()` 判断真实包含关系。
- URL 生成：`processing_utils.py` 当前通过 `client_utils.encode_file_path()` 生成 `/file=` URL，避免文件名中的空格、`#`、`%` 等字符造成路由解析歧义。

这些修复共同解决了两个问题：

- 上传阶段不能写出缓存目录之外的文件。
- 访问阶段不能用 `..` 把“看似在上传目录内”的路径解析到任意位置。

## 8. 审计结论

Gradio 的文件上传与文件访问功能天然形成一条安全边界：上传目录、缓存目录、显式允许目录内的文件可以被 `/file=` 暴露给前端。历史漏洞的本质是 `/file=` 对“路径是否位于上传目录内”的判断与最终文件打开语义不一致，导致攻击者借助上传接口获得可信目录路径后，通过目录穿越 payload 读取服务端任意可读文件。

当前源码已经在上传文件名、路径拼接、URL 编码和访问控制判断处加入防护。若要验证漏洞，应回退到修复前版本或在实验环境中复现旧逻辑；在当前 HEAD 上直接使用上述 PoC，预期会被 `is_allowed_file()` 拦截。
