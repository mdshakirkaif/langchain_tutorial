from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
loader=DirectoryLoader(path='books',
                       glob='*.pdf',
                       loader_cls=PyPDFLoader)
# docs=loader.load()            # take long time for large data docs all loaded at once
docs=loader.lazy_load()         # generate obj one by one

for document in docs:
    print(document.metadata)