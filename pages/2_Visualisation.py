from src.ui import *
import altair as alt
x,y=xy()
df=x.assign(classe=s.df.loc[x.index,s.target].astype(str))
nums=list(x.select_dtypes('number'))
cats=[k for k in x if k not in nums]
def show(chart):
    st.altair_chart(chart.properties(height=290),width='stretch')
base=alt.Chart(df).encode(color='classe:N')
if nums:
    n=st.selectbox('Mesure',nums)
    a,b=st.columns(2)
    with a:
        show(base.mark_bar(opacity=.75).encode(x=alt.X(n+':Q',bin=True),y='count()',xOffset='classe:N'))
    with b:
        show(base.mark_boxplot().encode(x='classe:N',y=n+':Q'))
if cats:
    k=st.selectbox('Catégorie',cats)
    show(base.mark_bar().encode(x=k+':N',xOffset='classe:N',y='count()',tooltip=['classe:N','count()']))
if len(nums)>1:
    st.subheader('Relations entre mesures')
    a,b=st.columns(2)
    i=a.selectbox('Abscisse',nums)
    j=b.selectbox('Ordonnée',nums,1)
    show(base.mark_circle(size=65,opacity=.65).encode(x=i+':Q',y=j+':Q',tooltip=[i+':Q',j+':Q','classe:N']).interactive())
    corr=x[nums].corr().rename_axis('A').reset_index().melt('A',var_name='B',value_name='r')
    show(alt.Chart(corr).mark_rect().encode(x='A:N',y='B:N',color=alt.Color('r:Q',scale=alt.Scale(domain=[-1,1],scheme='redblue')),tooltip=['A','B','r']))
