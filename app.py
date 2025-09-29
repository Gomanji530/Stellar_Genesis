from flask import Flask,send_file, jsonify, send_file,request,render_template,make_response

import numpy as np

import pandas as pd
from minisom import MiniSom
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
from astropy.coordinates import SkyCoord
import astropy.units as u
import matplotlib.pyplot as plt
import io
from astropy.table import Table, Column
from sklearn.preprocessing import MinMaxScaler
from tools.DataLoader import astronomy_dataloader
from models.SOM import *
from tools.utils import device_selector
from astropy.io import fits
from skimage.morphology import max_tree
import csv
from scipy.stats import gaussian_kde
import pyvo
from sklearn.manifold import MDS
from sklearn.decomposition import PCA
from skimage.morphology import max_tree
import json
import networkx as nx
import threading
import requests

app = Flask(__name__)


grayTree = None
loadData = None
loadAttributes = None
loadNewData = None
global_gray_image_data = None
loadData_lock = threading.Lock()



@app.route('/api/query', methods=['POST'])
def query_simbad(): 
    
    try:
        global loadData, loadAttributes
        data = request.get_json()
        object_name = data.get('object_name')

        result_table = Simbad.query_object(object_name)
        attributes = result_table.colnames
        if result_table is None:
            return jsonify({"error": f"没有找到与 '{object_name}' 相关的天体"}), 404
        
        result_str = result_table.pformat_all()
        with loadData_lock:
            loadData = result_str
            loadAttributes = attributes
    
        return jsonify({'data':result_str, 'attributes':attributes})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# @app.route('/api/cone_search', methods=['POST'])
# def cone_search():
#     data = request.get_json()
 
#     ra = float(data.get('ra'))
#     dec = float(data.get('dec'))
#     radius = float(data.get('radius'))
#     Vizier.ROW_LIMIT = 500
#     global loadData, loadAttributes
#     try:
#         c = SkyCoord(ra, dec, unit=(u.deg, u.deg), frame='icrs')
#         r = radius * u.arcminute
#         result_table = Simbad.query_region(c, radius=r)
    
#         result_str = result_table.pformat_all()
#         attributes = result_table.colnames
#         with loadData_lock:
#             loadData = result_str
#             loadAttributes = attributes
            
#         return jsonify({'data':result_str, 'attributes':attributes})

#     except Exception as e:
#         return str(e), 500



@app.route('/api/cone_search', methods=['POST'])
def cone_search():
    data = request.get_json()

    # 获取 ra、dec 和 radius 参数
    ra = float(data.get('ra'))
    dec = float(data.get('dec'))
    radius = float(data.get('radius'))
    Vizier.ROW_LIMIT = 500  # 限制返回数据数量

    global loadData, loadAttributes
    try:
        # 进行 cone 搜索
        c = SkyCoord(ra, dec, unit=(u.deg, u.deg), frame='icrs')
        r = radius * u.arcminute
        result_table = Simbad.query_region(c, radius=r)

        # 检查是否有返回数据
        if result_table is None or len(result_table) == 0:
            return jsonify({'data': [], 'attributes': [], 'message': 'No results found'}), 200

        # 检查是否已有 X, Y, Z 列
        if not all(col in result_table.colnames for col in ['X', 'Y', 'Z']):
            ra_vals = result_table['RA'].data
            dec_vals = result_table['DEC'].data

            x_vals, y_vals, z_vals = [], [], []

            # 计算 X, Y, Z
            for ra_str, dec_str in zip(ra_vals, dec_vals):
                try:
                    # 转换 RA 和 DEC 到 SkyCoord
                    coord = SkyCoord(ra_str, dec_str, unit=(u.hourangle, u.deg), frame='icrs')
                    ra_rad = coord.ra.rad
                    dec_rad = coord.dec.rad

                    # 球坐标转换成笛卡尔坐标
                    x = np.cos(dec_rad) * np.cos(ra_rad)
                    y = np.cos(dec_rad) * np.sin(ra_rad)
                    z = np.sin(dec_rad)

                    x_vals.append(None if np.isnan(x) else round(x, 6))
                    y_vals.append(None if np.isnan(y) else round(y, 6))
                    z_vals.append(None if np.isnan(z) else round(z, 6))

                except Exception as e:
                    # 处理异常时，添加 None 值
                    x_vals.append(None)
                    y_vals.append(None)
                    z_vals.append(None)

            # 将 X, Y, Z 列添加到结果表中
            result_table.add_column(Column(x_vals, name='X'))
            result_table.add_column(Column(y_vals, name='Y'))
            result_table.add_column(Column(z_vals, name='Z'))

        # 格式化数据，准备返回
        result_str = result_table.to_pandas().to_dict(orient='records')
        attributes = result_table.colnames

        # 更新全局数据
        with loadData_lock:
            loadData = result_str
            loadAttributes = attributes

        # 返回 JSON 数据给前端
        return jsonify({'data': result_str, 'attributes': attributes})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/adql_search', methods=['POST'])
def adql_search():

    try:
        data = request.get_json()

        adql_query = data.get('adql_query')
        catalog_url = data.get('catalog')

        if not catalog_url:
            return jsonify({"error": "Catalog URL is missing"}), 400

        if not adql_query:
            return jsonify({"error": "ADQL query is missing"}), 400

        service = pyvo.dal.TAPService(catalog_url)

        try:
            result = service.search(adql_query)
            
            # 将结果转换为 pandas DataFrame（方便处理）
            df = result.to_table().to_pandas()
            
        except pyvo.dal.DALFormatError as e:
            return jsonify({"error": f"Error during query execution: {str(e)}"}), 500
        except Exception as e:
            return jsonify({"error": f"Error during query execution: {str(e)}"}), 500

        # 转换为 JSON 格式
        result_str = df.to_json(orient='records')

        # 获取列名作为属性
        attributes = df.columns.tolist()


        # 返回结果
        return jsonify({'data': result_str, 'attributes': attributes})

    except Exception as e:
        # 捕获并打印任何其他未处理的异常
        print(f"Unexpected error: {str(e)}")
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500




@app.route('/api/download/<query_type>', methods=['GET'])
def download_file(query_type):

    global loadData


    data = loadData
    output = io.StringIO()
    if isinstance(data, list):
        data = ''.join(data)  
    output.write(data)
    output.seek(0)

    # 创建响应，返回文件给客户端
    response = make_response(output.getvalue())
    response.headers["Content-Disposition"] = f"attachment; filename={query_type}_query_result.txt"
    response.headers["Content-Type"] = "text/plain"

    return response

    

@app.route('/api/upload_fits', methods=['POST'])
def upload_fits():
    try:
        global loadData
        file = request.data
        with fits.open(io.BytesIO(file)) as hdul:
            data = hdul[1].data if len(hdul) > 1 else hdul[0].data
            result = data.tolist()
            attributes = data.columns.names if hasattr(data, 'columns') else None

        with loadData_lock:
            loadData = result
                
        return jsonify({'data':result, 'attributes':attributes})
    except Exception as e:
        print(f"处理 FITS 文件失败: {e}")
        return jsonify({"error": "FITS 文件处理失败"}), 400

@app.route('/api/upload_csv', methods=['POST'])
def upload_csv():
    try:
        global loadData
        file = request.data
        csv_data = pd.read_csv(io.BytesIO(file))
        result = csv_data.to_dict(orient='records')
        attributes = csv_data.columns.tolist()
        with loadData_lock:
            loadData = result
        return jsonify({'data':result, 'attributes':attributes})
    except Exception as e:
        print(f"处理 CSV 文件失败: {e}")
        return jsonify({"error": "CSV 文件处理失败"}), 400

def loadDefault():
    global loadData,loadAttributes
    cluster_name = 'Platais_8'
    obs_fits = Table.read(f'data/{cluster_name}.fits').to_pandas()
    #obs_data = np.array([obs_fits['x'], obs_fits['y'], obs_fits['z'], obs_fits['pmra'], obs_fits['pmdec'], obs_fits['bp_rp'], obs_fits['bp_g'], obs_fits['g_rp'], obs_fits['phot_g_mean_mag'],obs_fits['distance_gspphot'],obs_fits['radial_velocity']]).T
    obs_data = np.array([obs_fits['x'], obs_fits['y'], obs_fits['z']]).T
    obs_data = np.nan_to_num(obs_data, nan=0.0)
    columns = ['x', 'y', 'z']
    #columns = ['x', 'y', 'z', 'pmra', 'pmdec', 'bp_rp', 'bp_g', 'g_rp', 'phot_g_mean_mag','distance_gspphot','radial_velocity']
    with loadData_lock:
        loadData = obs_data
        loadAttributes = columns
    return obs_data,columns

def loadDefaultFor3D():
   
    cluster_name = 'Platais_8'
    obs_fits = Table.read(f'data/{cluster_name}.fits').to_pandas()
    obs_data = np.array([obs_fits['x'], obs_fits['y'], obs_fits['z'], obs_fits['pmra'], obs_fits['pmdec'], obs_fits['bp_rp'], obs_fits['bp_g'], obs_fits['g_rp'], obs_fits['phot_g_mean_mag'],obs_fits['distance_gspphot'],obs_fits['radial_velocity']]).T
    
    obs_data = np.nan_to_num(obs_data, nan=0.0)
   
    columns = ['x', 'y', 'z', 'pmra', 'pmdec', 'bp_rp', 'bp_g', 'g_rp', 'phot_g_mean_mag','distance_gspphot','radial_velocity']

    return obs_data,columns

@app.route('/api/load-default', methods=['GET'])
def load_default_atrributes():
    global loadData,loadAttributes
    cluster_name = 'Platais_8'
    obs_fits = Table.read(f'data/{cluster_name}.fits').to_pandas()
    obs_data = np.array([obs_fits['x'], obs_fits['y'], obs_fits['z'], obs_fits['pmra'], obs_fits['pmdec'], obs_fits['bp_rp'], obs_fits['bp_g'], obs_fits['g_rp'], obs_fits['phot_g_mean_mag'],obs_fits['distance_gspphot'],obs_fits['radial_velocity']]).T
    obs_data = np.nan_to_num(obs_data, nan=0.0)
    columns = ['x', 'y', 'z', 'pmra', 'pmdec', 'bp_rp', 'bp_g', 'g_rp', 'phot_g_mean_mag','distance_gspphot','radial_velocity']

    with loadData_lock:
        loadData = obs_data
        loadAttributes = columns
    return jsonify({'columns': columns})


@app.route('/api/save-selected-attributes', methods=['POST'])
def select_attributes():
    data = request.get_json()  # 获取 JSON 数据
    rangeValues = data.get('rangeValues')
    LoadData = data.get('LoadData')
    LoadDataColumns = data.get('LoadDataColumns')
    
    # df = pd.DataFrame.from_dict(LoadData, orient='index', columns=LoadDataColumns)
    df = pd.DataFrame(LoadData, columns=LoadDataColumns)

    scaler = MinMaxScaler()
    normalized_data = scaler.fit_transform(df)  # 归一化数据

    weights = np.array([rangeValues.get(col) for col in LoadDataColumns]) 
    weights=np.array(weights, dtype=np.float64)
    weighted_data = normalized_data * weights  # 每列按权重缩放

    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(weighted_data)

    scaler = MinMaxScaler(feature_range=(0, 100))

    # 对数据进行归一化
    data_2d_normalized = scaler.fit_transform(data_2d)
    data_2d_int = data_2d_normalized.astype(int)
    kde = gaussian_kde(data_2d.T)

    x_grid, y_grid = np.mgrid[data_2d[:, 0].min():data_2d[:, 0].max():100j, 
                            data_2d[:, 1].min():data_2d[:, 1].max():100j]
    positions = np.vstack([x_grid.ravel(), y_grid.ravel()])
    density = kde(positions).reshape(x_grid.shape)

       # 归一化
    density_normalized = (density - density.min()) / (density.max() - density.min())
    #0-255
    density_mapped = (density_normalized * 255).astype(np.uint8)

    #争对每个点的密度估计
    # 计算每个点的密度
    density_values = kde(data_2d.T)  # 直接在原始点上评估密度

    # 归一化密度值（可选）
    density_values = (density_values - density_values.min()) / (density_values.max() - density_values.min())

    # 如果需要整数映射：
    density_int = (density_values * 255).astype(np.uint8)
    
    return jsonify({'status': 'success', 'data_scatter_points':data_2d_int.tolist(),'gray_image':density_mapped.tolist(),"density_int":density_int.tolist()})

@app.route('/api/re-do-maxTree', methods=['POST'])
def reDoMaxtree():
    data = request.get_json()  # 获取 JSON 数据
    thresholdStep = data.get('thresholdStep')
    LoadData = data.get('LoadData')
    LoadDataColumns = data.get('LoadDataColumns')
    ScatterDataWithSub = data.get('ScatterDataWithSub')
    GrayImageDataWithSub = data.get('GrayImageDataWithSub')
    DensityIntDataWithSub = data.get('DensityIntDataWithSub')


    modified_data = apply_step_threshold(np.array(GrayImageDataWithSub), thresholdStep)
    P, S = max_tree(modified_data,connectivity=2)

    image_rav = modified_data.ravel()
    P_rav = P.ravel()
    tree_data = build_tree(P, S, image_rav) 

    d3_tree_data = {
        "name": "Root",
        "grayLevel": 0,
        "children": simplify_tree(tree_data)["children"] if tree_data else []
    }
    grayTree = build_tree(P, S, image_rav)


    return json.dumps(d3_tree_data, indent=4)


@app.route('/api/pointcloud', methods=['GET'])
def get_pointcloud():

    pointcloud_data , columns = loadDefaultFor3D()
    return jsonify({'data':pointcloud_data.tolist(), 'columns':columns})


def MDS():

    min_max = MinMaxScaler()
    data , columns = loadDefault()


    norm_obs_data = min_max.fit_transform(data)

    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(norm_obs_data)


    scaler = MinMaxScaler(feature_range=(0, 100))

    # 对数据进行归一化
    data_2d_normalized = scaler.fit_transform(data_2d)

    # 将数据转换为整数类型
    data_2d_int = data_2d_normalized.astype(int)

    kde = gaussian_kde(data_2d.T)
    x_grid, y_grid = np.mgrid[data_2d[:, 0].min():data_2d[:, 0].max():100j, 
                            data_2d[:, 1].min():data_2d[:, 1].max():100j]
    positions = np.vstack([x_grid.ravel(), y_grid.ravel()])
    density = kde(positions).reshape(x_grid.shape)

    # 归一化
    density_normalized = (density - density.min()) / (density.max() - density.min())
    #0-255
    density_mapped = (density_normalized * 255).astype(np.uint8)

    #争对每个点的密度估计
    # 计算每个点的密度
    density_values = kde(data_2d.T)  # 直接在原始点上评估密度

    # 归一化密度值（可选）
    density_values = (density_values - density_values.min()) / (density_values.max() - density_values.min())

    # 如果需要整数映射：
    density_int = (density_values * 255).astype(np.uint8)

    return density_mapped, data_2d_int.tolist(),density_int.tolist()
    # return density_mapped

@app.route('/api/som', methods=['GET'])
def gImage():

    gray_image, scatter_points,pointDensity= MDS()

    gray_image_data = gray_image.tolist()

    return jsonify({'image_data': gray_image_data, 'width': 100, 'height': 100, 'scatter_points': scatter_points,'pointDensity':pointDensity})
  
@app.route('/api/newSom', methods=['POST'])
def new_som():
    data = request.json
    selected_points = data.get('selected_points')
    

    with loadData_lock:
            selected_data = loadData[selected_points]  # 根据索引列表选取对应数据
    
    # PCA降维到2D
    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(selected_data)
    
    # 对降维结果进行归一化并转换为整数
    scaler = MinMaxScaler(feature_range=(0, 100))
    data_2d_normalized = scaler.fit_transform(data_2d)
    data_2d_int = data_2d_normalized.astype(int)
    
    # 生成密度估计
    kde = gaussian_kde(data_2d.T)
    x_grid, y_grid = np.mgrid[data_2d[:, 0].min():data_2d[:, 0].max():100j, 
                              data_2d[:, 1].min():data_2d[:, 1].max():100j]
    positions = np.vstack([x_grid.ravel(), y_grid.ravel()])
    density = kde(positions).reshape(x_grid.shape)

    # 将密度数据归一化到0-255范围
    density_normalized = (density - density.min()) / (density.max() - density.min())
    density_mapped = (density_normalized * 255).astype(np.uint8)

    # 返回灰度图和降维坐标数据
    return jsonify({
        'width': 100,
        'height': 100,
        'image_data': density_mapped.tolist(),
        'reduced_data': data_2d_int.tolist()
    })



@app.route('/api/newSom', methods=['POST'])
def newSom():
    data = request.get_json()  # 获取 JSON 数据  
    data_2d = np.array(data.get('data_2d') )

    scaler = MinMaxScaler(feature_range=(0, 100))

    # 对数据进行归一化
    data_2d_normalized = scaler.fit_transform(data_2d)

    # 将数据转换为整数类型
    data_2d_int = data_2d_normalized.astype(int)

    kde = gaussian_kde(data_2d.T)
    x_grid, y_grid = np.mgrid[data_2d[:, 0].min():data_2d[:, 0].max():100j, 
                            data_2d[:, 1].min():data_2d[:, 1].max():100j]
    positions = np.vstack([x_grid.ravel(), y_grid.ravel()])
    density = kde(positions).reshape(x_grid.shape)

    # 归一化
    density_normalized = (density - density.min()) / (density.max() - density.min())
    #0-255
    density_mapped = (density_normalized * 255).astype(np.uint8)

    gray_image_data = density_mapped.tolist()

    return jsonify({'image_data': gray_image_data, 'width': 100, 'height': 100, 'scatter_points': data_2d_int.tolist()})
  
    
@app.route('/api/detailedSom', methods=['POST'])
def detailed_som():
    # global loadData
    data = request.json
    loadData = data.get('LoadData')
    selected_points = data.get('selected_points')
    selectedRangeValue=data.get('selectedRangeValue')
    LoadDataColumns = data.get('LoadDataColumns')
    if selectedRangeValue  is not None :
        df = pd.DataFrame(loadData, columns=LoadDataColumns)
        scaler = MinMaxScaler()
        normalized_data = scaler.fit_transform(df)  # 归一化数据

        weights = np.array([selectedRangeValue.get(col) for col in LoadDataColumns]) 
        weights=np.array(weights, dtype=np.float64)
        weights_data = normalized_data * weights  # 每列按权重缩放
        selected_data = [weights_data[i] for i in selected_points if 0 <= i < len(weights_data)]

    else:

   
        selected_data = [loadData[i] for i in selected_points if 0 <= i < len(loadData)]


    # selected_data = loadData11[selected_points] 
 
     # PCA降维到2D
    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(selected_data)
    
    # 对降维结果进行归一化并转换为整数
    scaler = MinMaxScaler(feature_range=(0, 100))
    data_2d_normalized = scaler.fit_transform(data_2d)
    data_2d_int = data_2d_normalized.astype(int)
    
    # 生成密度估计
    kde = gaussian_kde(data_2d.T)
    x_grid, y_grid = np.mgrid[data_2d[:, 0].min():data_2d[:, 0].max():100j, 
                              data_2d[:, 1].min():data_2d[:, 1].max():100j]
    positions = np.vstack([x_grid.ravel(), y_grid.ravel()])
    density = kde(positions).reshape(x_grid.shape)

    # 将密度数据归一化到0-255范围
    density_normalized = (density - density.min()) / (density.max() - density.min())
    density_mapped = (density_normalized * 255).astype(np.uint8)

    # 返回灰度图和降维坐标数据
    return jsonify({
        'width': 100,
        'height': 100,
      
        'image_data': density_mapped.tolist(),
        'reduced_data': data_2d_int.tolist()
    })




def apply_step_threshold(data, step_size):
    data = np.array(data, dtype=np.float32)  # 强制转换为浮点数
    step_size = float(step_size)  # 确保 step_size 是浮点数

    if step_size == 0:  # 避免除零错误
        raise ValueError("step_size cannot be zero")

    # 进行计算
    new_data = (data // step_size) * step_size
    return new_data

def build_tree(P, S, image_rav):
    nodes = {}
    
    # 遍历 S
    for index in S:
        parent = P.flatten()[index]
        gray_level = int(image_rav[index])  # 获取当前节点的灰度值并转换为 int
        
        # 每个节点
        if index not in nodes:
            nodes[index] = {
                "name": f"{index}",
                "grayLevel": gray_level,  # 添加 grayLevel 属性
                "children": []
            }
        
        # 父子关系处理
        if parent != -1 and parent != index:
            if parent not in nodes:
                nodes[parent] = {
                    "name": f"{parent}",
                    "grayLevel": int(image_rav[parent]),  # 父节点的灰度值，转换为 int
                    "children": []
                }
            nodes[parent]["children"].append(nodes[index])

    # 找到根节点
    root = None
    for index in S:
        if P.flatten()[index] == index:  
            root = nodes[index]
            break

    return root

def simplify_tree(node):
    if not node["children"]:
        return node  

    node["children"] = [simplify_tree(child) for child in node["children"]]

    has_empty_child = False
    new_children = []
    
    for child in node["children"]:
        if child["children"]: 
            new_children.append(child)
        elif not has_empty_child: 
            new_children.append(child)
            has_empty_child = True  

    node["children"] = new_children
    
    return node

@app.route('/api/maxtree', methods=['GET'])
def compute_max_tree():
    global loadNewData,loadData
    # if loadNewData:
    #     data = loadNewData
    # else:
    data = loadData
    gray_image, _, _ = MDS()  
    threshold_step = int(request.args.get('thresholdStep', 50))  # 获取步长参数

    modified_data = apply_step_threshold(gray_image, threshold_step)

    P, S = max_tree(modified_data,connectivity=2)
    image_rav = modified_data.ravel()
    P_rav = P.ravel()
    tree_data = build_tree(P, S, image_rav) 
    global grayTree

    d3_tree_data = {
        "name": "Root",
        "grayLevel": 0,
        "children": simplify_tree(tree_data)["children"] if tree_data else []
    }
    grayTree = build_tree(P, S, image_rav)


    return json.dumps(d3_tree_data, indent=4)


@app.route('/api/newMaxTree', methods=['POST'])
def newMaxTree():
    data = request.get_json()  # 获取 JSON 数据  
    data1 = data.get("data_2d")
    data_2d = np.array(data1.get('data_2d') )

    threshold_step = int(data.get('thresholdStep'))

    scaler = MinMaxScaler(feature_range=(0, 100))

    # 对数据进行归一化
    data_2d_normalized = scaler.fit_transform(data_2d)

    # 将数据转换为整数类型
    data_2d_int = data_2d_normalized.astype(int)

    kde = gaussian_kde(data_2d.T)
    x_grid, y_grid = np.mgrid[data_2d[:, 0].min():data_2d[:, 0].max():100j, 
                            data_2d[:, 1].min():data_2d[:, 1].max():100j]
    positions = np.vstack([x_grid.ravel(), y_grid.ravel()])
    density = kde(positions).reshape(x_grid.shape)

    # 归一化
    density_normalized = (density - density.min()) / (density.max() - density.min())
    #0-255
    density_mapped = (density_normalized * 255).astype(np.uint8)

    gray_image = density_mapped.tolist()

    modified_data = apply_step_threshold(density_mapped, threshold_step)


    P, S = max_tree(modified_data,connectivity=2)
    image_rav = modified_data.ravel()
    P_rav = P.ravel()
    tree_data = build_tree(P, S, image_rav) 
    global grayTree

    d3_tree_data = {
        "name": "Root",
        "grayLevel": 0,
        "children": simplify_tree(tree_data)["children"] if tree_data else []
    }
    grayTree = build_tree(P, S, image_rav)


    return json.dumps(d3_tree_data, indent=4)


def find_selct_data(node, x, gray_value, result=None,current_level_nodes=None):
    if result is None:
        result = []

    if current_level_nodes is None:
        current_level_nodes = []

    # 在同一层中收集当前节点
    current_level_nodes.append(node)

    # 如果找到节点的 name 等于 x，收集该节点以及其子节点的名字
    if node['name'] == x:
        # 添加该层节点的名字
        result.append(node['name'])

        # 添加子节点的名字
        if 'children' in node:
            for child in node['children']:
                result.append(child['name'])
                # 递归收集子节点的子节点
                collect_all_children(child, result)
                # find_selct_data(child, x, gray_value, result)

        # 在该层寻找灰度值相同的其他节点
        for sibling_node in current_level_nodes:
            if sibling_node['name'] != x and sibling_node.get('grayLevel') == gray_value-1:
                result.append(sibling_node['name'])

        return result

    # 递归查找当前节点的子节点
    if 'children' in node:
        for child in node['children']:
            found = find_selct_data(child, x, gray_value, result,[])
            if found:
                return found

def collect_all_children(node, result):
    if 'children' in node:
        for child in node['children']:
            result.append(child['name'])
            collect_all_children(child, result)

def find_node_by_name(node, name):
    if node["name"] == name:
        return node  
    
    if "children" in node:
        for child in node["children"]:
            result = find_node_by_name(child, name)
            if result:  
                return result
    
    return None  

@app.route('/api/treeToGray', methods=['POST'])
def treeToGray():
   
    global grayTree
    data = request.get_json()
    name = data.get('name', None)
    gray = data.get('grayLevel',None)
    K = grayTree
    # gray = find_node_by_name(K, name)

    
    result = find_selct_data(K, name, gray)

    if name:

        return jsonify({'image_data': result}), 200
    else:
        return jsonify({"error": "No name provided"}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5050)
