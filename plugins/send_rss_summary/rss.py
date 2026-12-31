import asyncio
from pathlib import Path

import rssfetch
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from ncatbot.plugin import NcatBotPlugin

#: rssfetch 的配置文件固定放在插件目录下，不受运行时工作目录影响
CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"

#: 单次完整运行（抓取 + 摘要）的超时秒数
SUMMARY_TIMEOUT_SECONDS = 600
#: 单个订阅源抓取超时秒数
FETCH_TIMEOUT_SECONDS = 60
#: LLM 摘要生成超时秒数
LLM_TIMEOUT_SECONDS = 300
#: 失败或未生成摘要时的最大尝试次数
SUMMARY_MAX_ATTEMPTS = 3
#: 重试间隔秒数
SUMMARY_RETRY_DELAY_SECONDS = 30


class RssSender(NcatBotPlugin):
    target_id: int
    scheduler: AsyncIOScheduler

    async def on_load(self):
        self.logger.info(f"{self.name} 已加载")
        self.target_id = self.config.get("target_id", 0)
        if self.target_id == 0:
            self.logger.error("未配置 target_id，请在配置文件中添加 target_id")
            return
        self.scheduler = AsyncIOScheduler(timezone="Asia/Shanghai")
        self.scheduler.add_job(
            self.send_rss_summary,
            "cron",
            hour=6,
            minute=0,
            misfire_grace_time=300,
            coalesce=True,
            max_instances=1,
        )
        self.scheduler.start()

    async def on_close(self):
        self.logger.info(f"{self.name} 已卸载")
        self.scheduler.shutdown()

    async def send_rss_summary(self):
        config = rssfetch.load_config(CONFIG_PATH)
        if (
            getattr(config, "source", None) is not None
            and config.save_path
            and not Path(config.save_path).is_absolute()
        ):
            config.save_path = str(
                Path(config.source).resolve().parent / config.save_path
            )

        for attempt in range(1, SUMMARY_MAX_ATTEMPTS + 1):
            try:
                report = await asyncio.wait_for(
                    rssfetch.run(
                        config,
                        fetch_timeout=FETCH_TIMEOUT_SECONDS,  # type: ignore[call-arg]
                        llm_timeout=LLM_TIMEOUT_SECONDS,  # type: ignore[call-arg]
                    ),
                    timeout=SUMMARY_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                self.logger.error(
                    f"RSS 摘要生成超时（第 {attempt}/{SUMMARY_MAX_ATTEMPTS} 次）"
                )
            except Exception as exc:  # noqa: BLE001 - 网络/LLM 异常都值得重试
                self.logger.error(
                    f"RSS 摘要生成异常（第 {attempt}/{SUMMARY_MAX_ATTEMPTS} 次）: {exc}"
                )
            else:
                if report.summary_path is not None:
                    await self.api.qq.send_private_file(
                        self.target_id, str(report.summary_path)
                    )
                    return
                self.logger.error(
                    f"RSS 摘要生成失败（第 {attempt}/{SUMMARY_MAX_ATTEMPTS} 次）"
                )

            if attempt < SUMMARY_MAX_ATTEMPTS:
                await asyncio.sleep(SUMMARY_RETRY_DELAY_SECONDS)

        self.logger.error(f"RSS 摘要生成失败，已重试 {SUMMARY_MAX_ATTEMPTS} 次")
