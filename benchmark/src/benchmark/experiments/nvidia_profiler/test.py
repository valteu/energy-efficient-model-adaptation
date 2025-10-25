

if __name__ == "__main__":
   
    from benchmark.multiprocessing_util import MPQueueResultHandler, FileCacheResultHandler

    file_handler = FileCacheResultHandler("./out/log.csv")
    file_handler.set_columns(
        ("gpu_id", "timestamp", "power", "memory", "record_step"),
        (int, str, float, float, str),
    )
    res = file_handler.get_all()
    print(res)