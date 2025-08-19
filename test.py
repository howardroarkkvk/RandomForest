from collections import Counter

list1 =['i am the king of this world',
        'i am very bad at doing things regularly',
        'i go to office regularly','i am the king of this world']

am_list=[i for i in list1 if 'am' in i]
print(am_list)

list_with_counter=Counter(am_list)
sorted_counts=sorted(list_with_counter.items(),key=lambda x:x[1],reverse=False)
print(sorted_counts)
