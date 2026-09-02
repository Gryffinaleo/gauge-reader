#验证ModelScope token
from modelscope.hub.api import HubApi
api = HubApi()
api.login('ms-5d741532-9230-4f03-bd3f-6001814db630')

#数据集下载
from modelscope.msdatasets import MsDataset
ds =  MsDataset.load('ShanghaiSnake/gauge_reader_dataset')
#您可按需配置 subset_name、split，参照“快速使用”示例代码