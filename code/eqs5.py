import subprocess, zipfile, re, pickle
E = {
'1': r'R(s,t)=P\left(Y_{s,t}=1\mid\theta_s,\,t\right) \qquad (1)',
'2': r'\mu_i=\frac{\alpha_i}{\alpha_i+\beta_i}=\frac{k_i+\tfrac12}{n_i+1},\qquad u(\mu_i)=\sqrt{\frac{\alpha_i\beta_i}{(\alpha_i+\beta_i)^2(\alpha_i+\beta_i+1)}} \qquad (2)',
'3': r'w(c_i,c_j)=\frac{n_{ij}\,(r_{ij}+1)/2+K\,\bar{w}}{n_{ij}+K} \qquad (3)',
'4': r'\Phi(s,t)=\frac{\sum_{i\in P_t(s)} w_i\,\mu_i}{\sum_{i\in P_t(s)} w_i},\quad w_i=w(c_i,t) \qquad (4)',
'5': r'c_{\mu,i}=\frac{\partial\Phi}{\partial\mu_i}=\frac{w_i}{\sum_k w_k},\qquad c_{w,i}=\frac{\partial\Phi}{\partial w_i}=\frac{\mu_i-\Phi}{\sum_k w_k} \qquad (5)',
'6': r'\Phi_L(s,t)=\sigma\left(\beta_0+\beta_1\,\mathrm{logit}\,d_t+\beta_2\,\mathrm{logit}\,a_s+\beta_3\log(1+n_s)\right) \qquad (6)',
'7': r'\Phi_c(s,t)=g\left(\Phi(s,t)\right) \qquad (7)',
'8': r'u_R=\left(u_D^2+u_\mu^2+u_W^2+u_g^2\right)^{1/2}=\left(u_D^2+u_c^2\right)^{1/2} \qquad (8)',
'9': r'u_c^2(\Phi)=\sum_i c_{\mu,i}^2\,u^2(\mu_i)+\sum_i c_{w,i}^2\,u^2(w_i) \qquad (9)',
'10': r'u_D^2(b)=\mathrm{Cov}\left(\tilde R_A^{s},\,\tilde R_B^{s}\mid\Phi_c\in b\right) \qquad (10)',
}
out = {}
for k, v in E.items():
    open('e.md', 'w').write('$$' + v + '$$\n')
    subprocess.run(['pandoc', 'e.md', '-o', 'e.docx'], check=True)
    x = zipfile.ZipFile('e.docx').read('word/document.xml').decode()
    out[k] = re.search(r'(<m:oMathPara>.*?</m:oMathPara>)', x, re.S).group(1)
pickle.dump(out, open('/tmp/eq5/omml.pkl', 'wb')); print({k: len(v) for k, v in out.items()})
