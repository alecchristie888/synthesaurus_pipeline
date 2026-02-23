from django import template

register = template.Library()

@register.filter
def is_dict(obj):
    return isinstance(obj, dict)

@register.filter
def is_list(obj):
    return isinstance(obj, list)

@register.filter
def is_str(obj):
    return isinstance(obj, str)

@register.filter
def is_int(obj):
    return isinstance(obj, int)

@register.filter
def is_bool(obj):
    return isinstance(obj, bool)

# filter that converts from camelCase to Camel Case. Capitalizes the first letter of each word.
@register.filter
def camel_case_to_words(camel_case):
    words = []
    word = camel_case[0]
    for c in camel_case[1:]:
        if c.isupper():
            words.append(word)
            word = c
        else:
            word += c
    words.append(word)
    return ' '.join(words).capitalize()