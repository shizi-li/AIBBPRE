#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
云计算中可追责的身份基广播代理重加密方案
"""

from charm.toolbox.pairinggroup import PairingGroup, ZR, G1, GT, pair
import hashlib
import time
import statistics
import numpy as np

class TraceableIdentityBasedBroadcastProxyReEncryption:
    
    def __init__(self, group_name='SS512'):
        """
        初始化方案，设置双线性群
        """
        self.group = PairingGroup(group_name)
        self._ct_info = {}  # 存储密文相关信息
        self._debug = False  # 关闭调试输出
        self._irregular_ct_info = {}  # 存储不规则密文信息
        
        # 计时统计相关变量
        self.hash_times = []      # 哈希运算耗时列表 (ms)
        self.power_times = []     # 群幂运算耗时列表 (ms)
        self.pairing_times = []   # 双线性映射耗时列表 (ms)
        self.stats_collected = False  # 是否已收集统计数据
        self.setup_times = []     # 系统初始化耗时列表 (ms)
        self.judge_times = []     # 追责算法耗时列表 (ms)
        
    
    def reset_timing_stats(self):
        """重置所有计时统计数据"""
        self.hash_times = []
        self.power_times = []
        self.pairing_times = []
        self.setup_times = []
        self.judge_times = []
        self.stats_collected = False
    
    def H(self, data):
        """
        抗碰撞哈希函数 H: {0,1}* → ZR
        将任意数据哈希到ZR群（整数模群阶）
        """
        start_time = time.perf_counter()
        
        if isinstance(data, str):
            data = data.encode()
        result = self.group.hash(data, ZR)
        
        elapsed = (time.perf_counter() - start_time) * 1000
        self.hash_times.append(elapsed)
        
        return result
    
    def timed_power(self, base, exponent):
        """群幂运算"""
        start_time = time.perf_counter()
        result = base ** exponent
        elapsed = (time.perf_counter() - start_time) * 1000
        self.power_times.append(elapsed)
        return result
    
    def timed_pair(self, a, b):
        """双线性映射"""
        start_time = time.perf_counter()
        result = pair(a, b)
        elapsed = (time.perf_counter() - start_time) * 1000
        self.pairing_times.append(elapsed)
        return result
    
    def print_timing_stats(self):
        """打印所有运算耗时统计信息"""
        if not self.stats_collected:
            self.stats_collected = True
            
            print("\n" + "=" * 80)
            print("运算耗时统计（单次运算，单位：毫秒）")
            print("=" * 80)
            
            # 哈希运算统计
            if self.hash_times:
                avg_hash = statistics.mean(self.hash_times)
                min_hash = min(self.hash_times)
                max_hash = max(self.hash_times)
                print(f"\n[哈希运算 H()]")
                print(f"  执行次数: {len(self.hash_times)}")
                print(f"  平均耗时: {avg_hash:.6f} ms")
                print(f"  最小耗时: {min_hash:.6f} ms")
                print(f"  最大耗时: {max_hash:.6f} ms")
            
            # 群幂运算统计
            if self.power_times:
                avg_power = statistics.mean(self.power_times)
                min_power = min(self.power_times)
                max_power = max(self.power_times)
                print(f"\n[群幂运算 ^]")
                print(f"  执行次数: {len(self.power_times)}")
                print(f"  平均耗时: {avg_power:.6f} ms")
                print(f"  最小耗时: {min_power:.6f} ms")
                print(f"  最大耗时: {max_power:.6f} ms")
            
            # 双线性映射统计
            if self.pairing_times:
                avg_pairing = statistics.mean(self.pairing_times)
                min_pairing = min(self.pairing_times)
                max_pairing = max(self.pairing_times)
                print(f"\n[双线性映射 pair()]")
                print(f"  执行次数: {len(self.pairing_times)}")
                print(f"  平均耗时: {avg_pairing:.6f} ms")
                print(f"  最小耗时: {min_pairing:.6f} ms")
                print(f"  最大耗时: {max_pairing:.6f} ms")
            
            print("=" * 80)
    
    def SetUp(self, security_param, N):
        """
        系统初始化算法 SetUp(1^λ, N)
        输出公开参数 params 和主私钥 msk
        """
        start_time = time.perf_counter()
        
        # 生成四个互不相同的生成元（G 群）
        g1 = self.group.random(G1)
        g2 = self.group.random(G1)
        h1 = self.group.random(G1)
        h2 = self.group.random(G1)
        
        # 随机选择主私钥 α ∈ ZR
        alpha = self.group.random(ZR)
        
        # 预计算所有 i ∈ [1,N] 的 α^i 与对应幂项
        g1_pows = {}
        g2_pows = {}
        h1_pows = {}
        h2_pows = {}
        current_alpha = alpha  # α^1
        for i in range(1, N+1):
            g1_pows[i] = self.timed_power(g1, current_alpha)
            g2_pows[i] = self.timed_power(g2, current_alpha)
            h1_pows[i] = self.timed_power(h1, current_alpha)
            h2_pows[i] = self.timed_power(h2, current_alpha)
            current_alpha = current_alpha * alpha  # α^{i+1} = α^i * α
        
        # 计算双线性对
        e_g1_g2 = self.timed_pair(g1, g2)
        e_g1_h2 = self.timed_pair(g1, h2)
        
        params = {
            'g2': g2,
            'h1': h1,
            'h2': h2,
            'e_g1_g2': e_g1_g2,
            'e_g1_h2': e_g1_h2,
            'g1_alpha_pows': g1_pows,
            'g2_alpha_pows': g2_pows,
            'h1_alpha_pows': h1_pows,
            'h2_alpha_pows': h2_pows,
            'H': self.H
        }
        
        msk = {
            'alpha': alpha,
            'g1': g1
        }
        
        # 记录初始化耗时
        elapsed = (time.perf_counter() - start_time) * 1000
        self.setup_times.append(elapsed)
        
        return params, msk
    
    def KeyGen(self, msk, id_i, id_p, params):
        """用户密钥生成算法 KeyGen(msk, id_i, id_p, params)"""
        alpha = msk['alpha']  
        g1 = msk['g1']   
        h1 = params['h1']
        g2 = params['g2']
        
        H_id_i = self.H(id_i)
        H_id_p = self.H(id_p)
        
        # 计算 α + H(id_i)
        alpha_plus_H_i = alpha + H_id_i
        
        # 计算 1/(α + H(id_i))
        exponent_i = 1 / alpha_plus_H_i
        
        # X_i = h1^(1/(α + H(id_i)))
        X_i = self.timed_power(h1, exponent_i)
        
        # Y_i = g1^(1/(α + H(id_i)))
        Y_i = self.timed_power(g1, exponent_i)
        
        sk_i = (X_i, Y_i)
        
        # 代理私钥 sk_p = g2^(1/(α + H(id_p)))
        alpha_plus_H_p = alpha + H_id_p
        exponent_p = 1 / alpha_plus_H_p
        sk_p = self.timed_power(g2, exponent_p)
        
        return sk_i, sk_p
    
    def Enc_1(self, M, params, id_sender, id_proxy, S, msk):
        """
        一级加密算法 Enc_1(M, params, id, S)
        返回：(密文, 耗时ms)
        """
        start_time = time.perf_counter()
        
        g2 = params['g2']
        h1 = params['h1']
        h2 = params['h2']
        e_g1_g2 = params['e_g1_g2']
        e_g1_h2 = params['e_g1_h2']
        alpha = msk['alpha']
        
        # 随机选择 r ∈ ZR
        r = self.group.random(ZR)
        
        H_id = self.H(id_sender)
        H_id_p = self.H(id_proxy)
        
        # C0 = e(g1, h2)^r * M
        C0 = (self.timed_power(e_g1_h2, r)) * M
        
        # α + H(id)
        alpha_plus_H = alpha + H_id
        
        # C1 = h2^(r(α + H(id)))
        C1 = self.timed_power(h2, r * alpha_plus_H)
        
        # C2 = g2^(r(α + H(id)))
        C2 = self.timed_power(g2, r * alpha_plus_H)
        
        # C3 = h1^(r(α + H(id_p)))
        alpha_plus_H_p = alpha + H_id_p
        C3 = self.timed_power(h1, r * alpha_plus_H_p)
        
        # C4 = e(g1, g2)^r
        C4 = self.timed_power(e_g1_g2, r)
        
        # 计算 ∏_{id'∈S} (α + H(id'))
        product = self.group.init(ZR, 1)
        H_S = []
        for id_j in S:
            H_id_j = self.H(id_j)
            H_S.append(H_id_j)
            product = product * (alpha + H_id_j)
        
        # C5 = h2^(r * ∏(α + H(id')))
        C5 = self.timed_power(h2, r * product)
        
        # C6 = h1^(rα)
        C6 = self.timed_power(h1, r * alpha)
        
        level1_CT = (C0, C1, C2, C3, C4, C5, C6)
        
        # 保存信息供后续使用
        self._ct_info = {
            'r': r,
            'S': S,
            'H_S': H_S,
            'id_sender': id_sender,
            'id_proxy': id_proxy,
            'alpha': alpha,
            'product': product,
            'is_irregular': False
        }
        
        # 计算Enc_1耗时
        enc1_time = (time.perf_counter() - start_time) * 1000
        
        return level1_CT, enc1_time
    
    def ReKeyGen(self, sk_i):
        """重加密密钥生成算法 ReKeyGen(sk_i)"""
        X_i, Y_i = sk_i
        rk = X_i * Y_i
        return rk
    
    def Enc_2(self, rk, level1_CT, sk_p, params):
        """
        二级加密(重加密)算法 Enc_2(rk, level1_CT, sk_p)
        返回：(密文, 耗时ms)
        """
        start_time = time.perf_counter()
        
        C0, C1, C2, C3, C4, C5, C6 = level1_CT
        
        # 计算 C1 * C2
        C1_C2 = C1 * C2
        
        # 计算 e(rk, C1 * C2)
        e_rk_C1C2 = self.timed_pair(rk, C1_C2)
        
        # 计算 e(sk_p, C3)
        e_skp_C3 = self.timed_pair(sk_p, C3)
        
        # 计算 C0' = C0 * e(rk, C1*C2)^{-1} * e(sk_p, C3) * C4
        e_rk_C1C2_inv = self.timed_power(e_rk_C1C2, -1)
        C0_prime = C0 * e_rk_C1C2_inv * e_skp_C3 * C4
        
        # C1' = C5
        C1_prime = C5
        
        # C2' = C6
        C2_prime = C6
        
        level2_CT = (C0_prime, C1_prime, C2_prime)
        
        # 计算Enc_2耗时
        enc2_time = (time.perf_counter() - start_time) * 1000
        
        return level2_CT, enc2_time
    
    def Dec_1(self, sk, level1_CT):
        """
        一级解密算法 Dec_1(sk, level1_CT)
        返回：(明文, 耗时ms)
        """
        start_time = time.perf_counter()
        
        X_i, Y_i = sk
        C0, C1, C2, C3, C4, C5, C6 = level1_CT
        
        e_Y_C1 = self.timed_pair(Y_i, C1)
        e_Y_C1_inv = self.timed_power(e_Y_C1, -1)
        M_prime = C0 * e_Y_C1_inv
        
        # 计算Dec_1耗时
        dec1_time = (time.perf_counter() - start_time) * 1000
        
        return M_prime, dec1_time
    
    def Dec_2(self, sk_i, level2_CT, params, S, receiver_id, msk, is_irregular=False, original_r=None, r_prime_val=None):
        """
        二级解密算法 Dec_2(sk_i, level2_CT)
        返回：(明文, 耗时ms)
        """
        start_time = time.perf_counter()
        
        X_i, Y_i = sk_i
        C0_prime, C1_prime, C2_prime = level2_CT
        
        h1 = params['h1']
        h2 = params['h2']
        alpha = msk['alpha']
        
        # 找到接收者在集合S中的索引
        S_list = list(S)
        try:
            i = S_list.index(receiver_id)
        except ValueError:
            raise ValueError(f"接收者 {receiver_id} 不在集合S中")
        
        # 计算rho中的两个乘积因子
        factor_1 = self.group.init(ZR, 1)
        factor_2 = self.group.init(ZR, 1)
        for j, id_j in enumerate(S_list):
            H_j = self.H(id_j)
            if j != i:
                factor_1 = factor_1 * (alpha + H_j)
                factor_2 = factor_2 * H_j

        # rho计算
        inv_alpha = self.timed_power(alpha, -1)
        rho = (factor_1 -  factor_2) * inv_alpha
        
        # 计算核心参数
        h2_rho = self.timed_power(h2, rho)
        C2_prime_inv = self.timed_power(C2_prime, -1)
        e_h2rho_C2primeinv = self.timed_pair(h2_rho, C2_prime_inv)
        e_C1prime_Xi = self.timed_pair(C1_prime, X_i)
        inner = e_h2rho_C2primeinv * e_C1prime_Xi
        factor_2_inv = self.timed_power(factor_2, -1)
        T = self.timed_power(inner, factor_2_inv)
        
        # 计算明文
        M_prime = T * C0_prime
        
        # 计算Dec_2耗时
        dec2_time = (time.perf_counter() - start_time) * 1000
        
        return M_prime, dec2_time
    
    def generate_irregular_ciphertext(self, params, M, id_sender, id_proxy, S, msk, r=None, r_prime=None):
        """生成不规则密文用于追责判定"""
        g2 = params['g2']
        h1 = params['h1']
        h2 = params['h2']
        e_g1_g2 = params['e_g1_g2']
        e_g1_h2 = params['e_g1_h2']
        alpha = msk['alpha']
        g1 = msk['g1'] 
        
        # 随机生成r和r'
        if r is None:
            r = self.group.random(ZR)
        if r_prime is None:
            r_prime = self.group.random(ZR)
        
        # 计算哈希值
        H_id = self.H(id_sender)
        H_id_p = self.H(id_proxy)
        
        # 计算 e(h1, h2)
        e_h1_h2 = self.timed_pair(h1, h2)

        # 计算C0
        term1 = self.timed_power(e_g1_h2, r)
        term2 = self.timed_power(e_h1_h2, r - r_prime)
        C0 = term1 * M * term2
        
        # 计算其他密文组件
        C1 = self.timed_power(h2, r * (alpha + H_id))
        C2 = self.timed_power(g2, r * (alpha + H_id))
        C3 = self.timed_power(h1, r * (alpha + H_id_p))
        C4 = self.timed_power(e_g1_g2, r)
        
        # 计算乘积项
        product = self.group.init(ZR, 1)
        H_S = []
        for id_j in S:
            H_id_j = self.H(id_j)
            H_S.append(H_id_j)
            product = product * (alpha + H_id_j)
        
        C5 = self.timed_power(h2, r_prime * product)
        C6 = self.timed_power(h1, r_prime * alpha)
        
        irregular_CT = (C0, C1, C2, C3, C4, C5, C6)
        
        # 保存不规则密文信息
        self._irregular_ct_info = {
            'r': r_prime,          
            'original_r': r,       
            'r_prime': r_prime,    
            'is_irregular': True,  
            'S': S,
            'H_S': H_S,
            'id_sender': id_sender,
            'id_proxy': id_proxy,
            'alpha': alpha,
            'product': product
        }
        
        return irregular_CT, r, r_prime, product

    def Judge(self, decryptor, id_sender, id_proxy, id_i, params, msk, M, S):
        """
        追责判定算法
        返回：(判定结果, 耗时ms)
        """
        start_time = time.perf_counter()
        
        print("\n" + "=" * 60)
        print("开始追责判定")
        print("=" * 60)
        print(f"数据所有者: {id_sender}")
        print(f"代理: {id_proxy}")
        #print(f"嫌疑用户: {id_i}")
        print(f"接收者集合: {S}")
        
        try:
            # 步骤1：测试合法二级密文
            print("\n[步骤1] 测试合法二级密文...")
            legit_level1, _ = self.Enc_1(M, params, id_sender, id_proxy, S, msk)
            rk = self.ReKeyGen(self._owner_sk)
            legit_level2, _ = self.Enc_2(rk, legit_level1, self._proxy_sk, params)
            
            try:
                result_legit = decryptor(legit_level2, is_irregular=False)
                can_decrypt_level2 = (result_legit == M)
                print(f"  ├─ 二级密文解密结果: {str(result_legit)[:50]}...")
                print(f"  ├─ 原始明文: {str(M)[:50]}...")
                print(f"  └─ 解密匹配: {can_decrypt_level2}")
            except Exception as e:
                result_legit = None
                can_decrypt_level2 = False
                print(f"  ├─ 二级密文解密失败: {str(e)[:50]}")
                print(f"  └─ 解密匹配: {can_decrypt_level2}")
            
            # 若能解密二级密文 → 判定为用户
            if can_decrypt_level2:
                print("\n✓ 解密设备能解密合法二级密文 → 判定为【用户】")
                final_result = "用户"
            else:
                # 步骤2：测试不规则密文
                print("\n[步骤2] 二级密文解密失败，测试不规则密文...")
                irregular_CT, r, r_prime, product = self.generate_irregular_ciphertext(
                    params, M, id_sender, id_proxy, S, msk
                )
                
                try:
                    result_irregular = decryptor(irregular_CT, is_irregular=True, r=r, r_prime=r_prime)
                    can_decrypt_irregular = (result_irregular == M)
                    print(f"  ├─ 不规则密文解密结果: {str(result_irregular)[:50]}...")
                    print(f"  ├─ 原始明文: {str(M)[:50]}...")
                    print(f"  └─ 解密匹配: {can_decrypt_irregular}")
                except Exception as e:
                    result_irregular = None
                    can_decrypt_irregular = False
                    print(f"  ├─ 不规则密文解密失败: {str(e)[:50]}")
                    print(f"  └─ 解密匹配: {can_decrypt_irregular}")
                
                # 步骤3：综合判定
                print("\n[步骤3] 综合判定...")
                if can_decrypt_irregular:
                    print("✓ 解密设备无法解密二级密文，但能解密不规则密文 → 判定为【代理】")
                    final_result = "代理"
                else:
                    print("✗ 解密设备既无法解密二级密文，也无法解密不规则密文 → 判定为【数据拥有者】")
                    final_result = "数据拥有者"
                    
        except Exception as e:
            print(f"\n判定过程出错: {e}")
            import traceback
            traceback.print_exc()
            final_result = "未知"
        
        # 计算追责算法耗时
        judge_time = (time.perf_counter() - start_time) * 1000
        self.judge_times.append(judge_time)
        
        return final_result, judge_time

    def set_keys(self, owner_sk, proxy_sk):
        """设置数据所有者和代理的私钥"""
        self._owner_sk = owner_sk
        self._proxy_sk = proxy_sk

    def judge_performance_test(self, user_counts=[100,200,300,400,500], repeat_times=20):
        """
        追责算法性能测试函数
        """
        print("\n" + "=" * 80)
        print("追责算法（Judge）性能测试开始")
        print("=" * 80)
        print(f"用户数量集合: {user_counts}")
        print(f"每组实验重复次数: {repeat_times}")
        print("=" * 80)
        
        # 初始化结果存储
        results = {
            'user_count': [],
            'judge_avg': [],
            'judge_std': []
        }
        
        # 系统基础参数
        security_param = 128
        
        for user_count in user_counts:
            print(f"\n[测试] 用户数量: {user_count}")
            print("-" * 60)
            
            # 存储单次实验耗时
            single_judge_times = []
            
            # 1. 初始化系统
            params, msk = self.SetUp(security_param, user_count)
            
            # 2. 生成身份和密钥
            id_owner = f"owner_{user_count}"
            id_proxy = f"proxy_{user_count}"
            receivers = [f"user_{j}" for j in range(user_count)]
            test_receiver = receivers[0]
            
            # 生成密钥
            sk_owner, _ = self.KeyGen(msk, id_owner, id_proxy, params)
            _, sk_proxy = self.KeyGen(msk, id_proxy, id_proxy, params)
            sk_receiver, _ = self.KeyGen(msk, test_receiver, id_proxy, params)
            self.set_keys(sk_owner, sk_proxy)
            
            # 生成明文
            M = self.group.random(GT)
            
            # 定义测试用的解密器
            def proxy_decryptor(ct, is_irregular=False, r=None, r_prime=None):
                if len(ct) == 7:  # 处理一级密文（不规则）
                    if is_irregular:
                        rk_proxy = self.ReKeyGen(sk_owner)
                        level2_irr, _ = self.Enc_2(rk_proxy, ct, sk_proxy, params)
                        result, _ = self.Dec_2(
                            sk_receiver, level2_irr, params, receivers, test_receiver, msk,
                            is_irregular=True, original_r=r, r_prime_val=r_prime
                        )
                        return result
                    else:
                        raise ValueError("仅处理不规则密文")
                else:
                    raise ValueError("无法处理二级密文")
            
            # 重复实验
            for i in range(repeat_times):
                if (i+1) % 5 == 0:
                    print(f"  进度: {i+1}/{repeat_times}")
                
                # 执行追责算法
                _, judge_time = self.Judge(
                    proxy_decryptor, id_owner, id_proxy, test_receiver, 
                    params, msk, M, receivers
                )
                single_judge_times.append(judge_time)
            
            # 计算统计值
            judge_avg = statistics.mean(single_judge_times)
            #judge_std = statistics.stdev(single_judge_times) if len(single_judge_times) > 1 else 0
            
            # 存储结果
            results['user_count'].append(user_count)
            results['judge_avg'].append(judge_avg)
            #results['judge_std'].append(judge_std)
            
            # 打印当前组结果
            print(f"\n  追责算法(Judge) - 平均耗时: {judge_avg:.4f} ms")
            #print(f"  追责算法(Judge) - 标准差: {judge_std:.4f} ms")
        
        # 生成汇总报告
        print("\n" + "=" * 80)
        print("追责算法性能测试汇总（单位：毫秒）")
        print("=" * 80)
        print(f"{'用户数':<8} {'Judge平均耗时':<15}")
        print("-" * 40)
        for i in range(len(results['user_count'])):
            uc = results['user_count'][i]
            j_avg = results['judge_avg'][i]
            #j_std = results['judge_std'][i]
            
            print(f"{uc:<8} {j_avg:<15.4f}")
        
        return results

    def batch_performance_test(self, user_counts=[100,200,300,400,500], repeat_times=20):
        """
        全流程性能测试函数（系统初始化/加密/解密）
        """
        print("\n" + "=" * 80)
        print("全流程性能测试开始")
        print("=" * 80)
        print(f"用户数量集合: {user_counts}")
        print(f"每组实验重复次数: {repeat_times}")
        print("=" * 80)
        
        # 初始化结果存储
        results = {
            'user_count': [],
            'setup_avg': [],
            'enc1_avg': [],
            'enc2_avg': [],
            'dec1_avg': [],
            'dec2_avg': []
        }
        
        # 系统基础参数
        security_param = 128
        
        for user_count in user_counts:
            print(f"\n[测试] 用户数量: {user_count}")
            print("-" * 60)
            
            # 存储单次实验耗时
            setup_times = []
            enc1_times = []
            enc2_times = []
            dec1_times = []
            dec2_times = []
            
            for i in range(repeat_times):
                if (i+1) % 5 == 0:
                    print(f"  进度: {i+1}/{repeat_times}")
                
                # 重置计时统计
                self.reset_timing_stats()
                
                # 1. 系统初始化
                start_setup = time.perf_counter()
                params, msk = self.SetUp(security_param, user_count)
                setup_time = (time.perf_counter() - start_setup) * 1000
                setup_times.append(setup_time)
                
                # 2. 生成身份和密钥
                id_owner = f"owner_{user_count}_{i}"
                id_proxy = f"proxy_{user_count}_{i}"
                receivers = [f"user_{j}" for j in range(user_count)]
                test_receiver = receivers[0]
                
                # 生成密钥
                sk_owner, _ = self.KeyGen(msk, id_owner, id_proxy, params)
                _, sk_proxy = self.KeyGen(msk, id_proxy, id_proxy, params)
                sk_receiver, _ = self.KeyGen(msk, test_receiver, id_proxy, params)
                
                # 3. 生成明文
                M = self.group.random(GT)
                
                # 4. 一级加密
                level1_CT, enc1_time = self.Enc_1(M, params, id_owner, id_proxy, receivers, msk)
                enc1_times.append(enc1_time)
                
                # 5. 重加密（二级加密）
                rk = self.ReKeyGen(sk_owner)
                level2_CT, enc2_time = self.Enc_2(rk, level1_CT, sk_proxy, params)
                enc2_times.append(enc2_time)
                
                # 6. 一级解密
                _, dec1_time = self.Dec_1(sk_owner, level1_CT)
                dec1_times.append(dec1_time)
                
                # 7. 二级解密
                _, dec2_time = self.Dec_2(sk_receiver, level2_CT, params, receivers, test_receiver, msk)
                dec2_times.append(dec2_time)
            
            # 计算平均值
            setup_avg = statistics.mean(setup_times)
            enc1_avg = statistics.mean(enc1_times)
            enc2_avg = statistics.mean(enc2_times)
            dec1_avg = statistics.mean(dec1_times)
            dec2_avg = statistics.mean(dec2_times)
            
            # 存储结果
            results['user_count'].append(user_count)
            results['setup_avg'].append(setup_avg)
            results['enc1_avg'].append(enc1_avg)
            results['enc2_avg'].append(enc2_avg)
            results['dec1_avg'].append(dec1_avg)
            results['dec2_avg'].append(dec2_avg)
            
            # 打印当前组结果
            print(f"\n  系统初始化(SetUp) - 平均耗时: {setup_avg:.4f} ms")
            print(f"  一级加密(Enc₁)    - 平均耗时: {enc1_avg:.4f} ms")
            print(f"  重加密(Enc₂)      - 平均耗时: {enc2_avg:.4f} ms")
            print(f"  一级解密(Dec₁)    - 平均耗时: {dec1_avg:.4f} ms")
            print(f"  二级解密(Dec₂)    - 平均耗时: {dec2_avg:.4f} ms")
        
        # 生成汇总报告
        print("\n" + "=" * 80)
        print("全流程性能测试汇总报告（单位：毫秒）")
        print("=" * 80)
        print(f"{'用户数':<8} {'SetUp平均':<12} {'Enc₁平均':<12} {'Enc₂平均':<12} {'Dec₁平均':<12} {'Dec₂平均':<12}")
        print("-" * 75)
        for i in range(len(results['user_count'])):
            uc = results['user_count'][i]
            s_avg = results['setup_avg'][i]
            e1_avg = results['enc1_avg'][i]
            e2_avg = results['enc2_avg'][i]
            d1_avg = results['dec1_avg'][i]
            d2_avg = results['dec2_avg'][i]
            
            print(f"{uc:<8} {s_avg:<12.4f} {e1_avg:<12.4f} {e2_avg:<12.4f} {d1_avg:<12.4f} {d2_avg:<12.4f}")
        
        return results

def main():
    """
    主函数：执行所有测试
    """
    print("=" * 70)
    print("可追责的身份基广播代理重加密方案")
    print("=" * 70)
    
    # 初始化方案
    scheme = TraceableIdentityBasedBroadcastProxyReEncryption('SS512')
    
    # ========== 1. 追责算法批量性能测试 ==========
    print("\n" + "=" * 70)
    print("执行追责算法批量性能测试")
    print("=" * 70)
    judge_perf_results = scheme.judge_performance_test(
        user_counts=[100,200,300,400,500],
        repeat_times=20
    )
    
    # ========== 2. 完整功能测试 ==========
    print("\n" + "=" * 70)
    print("执行完整功能测试")
    print("=" * 70)
    
    # 重置计时统计
    scheme.reset_timing_stats()
    
    # 系统参数
    security_param = 128
    N = 600

    print("\n[1] 系统初始化...")
    print(f"安全参数 λ = {security_param}")
    print(f"最大用户数 N = {N}")
    
    params, msk = scheme.SetUp(security_param, N)
    print("✓ 系统初始化完成")
    
    # 定义身份
    id_owner = "alice"
    id_proxy = "cloud_server"
    id_receiver1 = "bob"
    id_receiver2 = "charlie"
    id_receiver3 = "david"
    
    receivers = [id_receiver1, id_receiver2, id_receiver3]
    
    print(f"\n[2] 密钥生成...")
    print(f"数据所有者: {id_owner}")
    print(f"代理: {id_proxy}")
    print(f"接收者集合: {receivers}")
    
    # 生成密钥
    sk_owner, _ = scheme.KeyGen(msk, id_owner, id_proxy, params)
    print(f"✓ 数据所有者私钥生成完成")
    
    _, sk_proxy = scheme.KeyGen(msk, id_proxy, id_proxy, params)
    print(f"✓ 代理私钥生成完成")
    
    sk_receivers = {}
    for receiver in receivers:
        sk_receiver, _ = scheme.KeyGen(msk, receiver, id_proxy, params)
        sk_receivers[receiver] = sk_receiver
        print(f"✓ 接收者 {receiver} 私钥生成完成")

    scheme.set_keys(sk_owner, sk_proxy)
    
    print("\n[3] 一级加密...")
    M = scheme.group.random(GT)
    print(f"原始明文 M: {str(M)[:50]}...")
    
    level1_CT, _ = scheme.Enc_1(M, params, id_owner, id_proxy, receivers, msk)
    print("✓ 一级密文生成完成")
    
    print("\n[4] 一级解密...")
    print("数据所有者使用私钥 Y 解密一级密文")
    
    M_dec1, _ = scheme.Dec_1(sk_owner, level1_CT)
    
    print("\n" + "-" * 50)
    print("一级解密结果对比:")
    print(f"原始明文 M:      {str(M)[:50]}...")
    print(f"解密结果 M_dec1: {str(M_dec1)[:50]}...")
    print(f"解密成功: {M_dec1 == M}")
    print("-" * 50)
    
    print("\n[5] 重加密密钥生成...")
    rk = scheme.ReKeyGen(sk_owner)
    print(f"✓ 重加密密钥生成完成")
    
    print("\n[6] 二级加密(重加密)...")
    level2_CT, _ = scheme.Enc_2(rk, level1_CT, sk_proxy, params)
    print("✓ 二级密文生成完成")
    
    print("\n[7] 二级解密...")
    print("接收者使用自身私钥 X_i 解密二级密文")
    print("=" * 60)
    
    # 测试二级解密
    all_success = True
    for receiver in receivers:
        print(f"\n接收者 {receiver} 解密:")
        print("-" * 40)
        sk_receiver = sk_receivers[receiver]
        
        try:
            M_dec2, _ = scheme.Dec_2(sk_receiver, level2_CT, params, receivers, receiver, msk)
            success = (M_dec2 == M)
            
            print(f"  原始明文 M:      {str(M)[:50]}...")
            print(f"  解密结果 M_dec2: {str(M_dec2)[:50]}...")
            print(f"  解密成功: {success}")
            
            if not success:
                all_success = False
        except Exception as e:
            print(f"  解密失败: {e}")
            all_success = False
        print("-" * 40)
    
    print("=" * 60)
    if all_success:
        print("✓ 所有接收者都成功解密！")
    else:
        print("⚠️ 部分接收者解密失败！")
    
    print("\n" + "=" * 70)
    print("追责判定测试")
    print("=" * 70)
    
    print("\n[8] 创建三类解密设备...")
    
    # 1. 数据拥有者解密设备
    def owner_decryptor(ct, is_irregular=False, r=None, r_prime=None):
        if len(ct) == 7:  # 仅处理一级密文
            result, _ = scheme.Dec_1(sk_owner, ct)
            return result
        else:  # 二级密文直接返回失败
            raise ValueError("数据拥有者设备无法处理二级密文")
    
    # 2. 代理解密设备
    def proxy_decryptor(ct, is_irregular=False, r=None, r_prime=None):
        if len(ct) == 7:  # 处理一级密文（合法/不规则）
            sk_suspect = sk_receivers[id_receiver1]
            if is_irregular:
                rk_proxy = scheme.ReKeyGen(sk_owner)
                level2_irr, _ = scheme.Enc_2(rk_proxy, ct, sk_proxy, params)
                result, _ = scheme.Dec_2(
                    sk_suspect, level2_irr, params, receivers, id_receiver1, msk,
                    is_irregular=True, original_r=r, r_prime_val=r_prime
                )
                return result
            else:
                raise ValueError("代理设备仅能解密不规则密文")
        else:
            raise ValueError("代理解密设备无法处理二级密文")
    
    # 3. 用户解密设备
    def user_decryptor(ct, is_irregular=False, r=None, r_prime=None):
        if len(ct) == 3:  # 仅处理二级密文
            sk_user = sk_receivers[id_receiver1]
            result, _ = scheme.Dec_2(
                sk_user, ct, params, receivers, id_receiver1, msk,
                is_irregular=is_irregular, original_r=r, r_prime_val=r_prime
            )
            return result
        else:  # 一级密文直接失败
            raise ValueError("用户设备无法处理一级密文")
    
    print("✓ 三类解密设备创建完成")
    
    # 测试1：数据拥有者场景
    print("\n[9] 测试判定算法 - 数据拥有者场景...")
    result_owner, _ = scheme.Judge(
        owner_decryptor, id_owner, id_proxy, id_receiver1, 
        params, msk, M, receivers
    )
    print(f"最终判定结果: {result_owner}")
    
    # 测试2：代理场景
    print("\n[10] 测试判定算法 - 代理场景...")
    result_proxy, _ = scheme.Judge(
        proxy_decryptor, id_owner, id_proxy, id_receiver1,
        params, msk, M, receivers
    )
    print(f"最终判定结果: {result_proxy}")
    
    # 测试3：用户场景
    print("\n[11] 测试判定算法 - 用户场景...")
    result_user, _ = scheme.Judge(
        user_decryptor, id_owner, id_proxy, id_receiver1,
        params, msk, M, receivers
    )
    print(f"最终判定结果: {result_user}")
   
    # 打印功能测试的运算耗时统计
    scheme.print_timing_stats()

    # ========== 3. 全流程批量性能测试 ==========
    print("\n" + "=" * 70)
    print("执行全流程批量性能测试")
    print("=" * 70)
    full_perf_results = scheme.batch_performance_test(
        user_counts=[100,200,300,400,500],
        repeat_times=20
    )
    
    print("\n" + "=" * 70)
    print("所有测试完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()