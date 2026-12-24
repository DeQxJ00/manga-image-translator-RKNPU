# Manga Image Translator · RKNPU 中文文档

[Docker Compose 启动和模型放置](README.md#docker-compose-启动-web-和-api) · [中文首页与快速开始](README.md) · [Web 与 API](docker/rknpu/WEB.md) · [模型清单与部署](docker/rknpu/README.md) · [原项目中文说明](README_UPSTREAM_CN.md)

**实测平台为 Radxa ROCK 5B（Rockchip RK3588），运行 Linux ARM64 和 Docker。** [板端实测](README.md#rock-5b-实测)包含五页单核检测、识别与擦除，以及三核整话翻译。其他开发板和芯片尚未验证。

模型需另行准备。可直接拉取 GHCR 镜像，也可以在开发板上从源码构建。启动 Web 后，可从 [Suwayomi API 设置页](docker/rknpu/WEB.md#suwayomi-api)进入专用接口文档 `/suwayomi/docs`，查看单页、整话、放大和异步任务接口。
